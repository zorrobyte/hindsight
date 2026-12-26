"""hindsight_correct / hindsight_forget, and what keeps a retired fact from coming back."""

from __future__ import annotations

import json
import sys
import types
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from conftest import plugin

corrections = sys.modules["hindsight_hermes.corrections"]


class ApiError(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.status = status


class FakeBank:
    """A Hindsight bank in memory: facts, observations over them, documents, and the calls made."""

    def __init__(self):
        self.facts: dict[str, types.SimpleNamespace] = {}
        self.texts: dict[str, str] = {}
        self.retains: list[dict] = []
        self.calls: list[str] = []
        self.down = False
        self.refuse_retain = 0
        self.memory = self.documents = self.operations = self

    def learn(self, text, doc="chat-old", *, tags=(), sources=None, said=None, id=None):
        fact = types.SimpleNamespace(
            id=id or str(uuid.uuid4()),
            text=text,
            type="observation" if sources else "world",
            fact_type="observation" if sources else "world",
            document_id=None if sources else doc,
            state="valid",
            tags=list(tags),
            source_memory_ids=sources,
            mentioned_at=(said or datetime.now(timezone.utc)).isoformat(),
            created_at=datetime.now(timezone.utc),
            consolidated_at="2026-01-01",
        )
        self.facts[fact.id] = fact
        if not sources:
            self.texts.setdefault(doc, text)
        return fact

    def valid(self):
        return sorted(f.text for f in self.facts.values() if f.state == "valid" and f.type != "observation")

    def _call(self, name):
        self.calls.append(name)
        if self.down:
            raise ConnectionError("connection refused")

    async def arecall(self, *, bank_id, query, types=None, **_):
        self._call("recall")
        wanted = types or ["world", "observation"]
        hits = [f for f in self.facts.values() if f.state == "valid" and f.type in wanted]
        return globals()["types"].SimpleNamespace(results=hits)

    async def alist_memories(self, *, bank_id, search_query="", document_id=None, start_date=None, **_):
        self._call("list")
        since = datetime.fromisoformat(start_date) if start_date else None
        items = [
            f
            for f in self.facts.values()
            if f.state == "valid"
            and search_query.lower() in f.text.lower()
            and document_id in (None, f.document_id)
            and (since is None or f.created_at >= since)
        ]
        return types.SimpleNamespace(items=items)

    async def aget_memory(self, *, bank_id, memory_id):
        self._call("get")
        if memory_id not in self.facts:
            raise ApiError(404)
        return self.facts[memory_id]

    async def update_memory(self, *, bank_id, memory_id, update_memory_request):
        self._call("update")
        fact = self.facts[memory_id]
        if update_memory_request.text:
            fact.text = update_memory_request.text
        if update_memory_request.state:
            fact.state = str(getattr(update_memory_request.state, "value", update_memory_request.state))
        for other in list(self.facts.values()):  # as the server does: summaries built on it go
            if memory_id in (other.source_memory_ids or ()):
                del self.facts[other.id]

    async def get_document(self, *, bank_id, document_id):
        self._call("document")
        return types.SimpleNamespace(original_text=self.texts.get(document_id))

    async def get_operation_status(self, *, bank_id, operation_id):
        self._call("status")
        return types.SimpleNamespace(status="completed")

    async def aretain_batch(self, **kwargs):
        self._call("retain")
        if self.refuse_retain:
            raise ApiError(self.refuse_retain)
        self.retains.append(kwargs)
        doc = kwargs.get("document_id") or "note"
        if doc.startswith("correction-"):
            self.learn(kwargs["items"][0]["content"], doc, tags=kwargs["items"][0].get("tags", ()))
        return types.SimpleNamespace(operation_id=kwargs.get("operation_id"), operation_ids=None)

    async def areflect(self, **_):
        return types.SimpleNamespace(text="They work at Contoso.")

    async def aclose(self):
        pass


@pytest.fixture
def judge(monkeypatch):
    """Stands in for Hermes' model: a rule per question. ``None`` is a model that cannot be reached."""
    state = types.SimpleNamespace(wrong=[], mixed={}, restated=False, claims=[], available=True, asked=[])

    def ask(system, user):
        state.asked.append(user)
        if not state.available:
            return None
        if "later text" in system:
            return {"restated": state.restated}
        if "notes about the user" in system:
            return {"claims": state.claims}
        changes = []
        for line in user.split("MEMORIES:\n")[1].splitlines():
            n, text = line.split(". ", 1)
            text = json.loads(text)
            if text in state.mixed:
                changes.append({"n": int(n), "verdict": "mixed", "rest": state.mixed[text]})
            elif text in state.wrong:
                changes.append({"n": int(n), "verdict": "wrong"})
        return {"changes": changes}

    monkeypatch.setattr(corrections, "_ask_model", ask)
    return state


@pytest.fixture
def memory(provider, judge, monkeypatch):
    """(provider, bank) whose background passes run only when a test runs them."""
    monkeypatch.setattr(plugin.HindsightMemoryProvider, "_wake_corrections", lambda self: None)
    bank = FakeBank()

    def make(config=None, **kwargs):
        instance, _ = provider({"bank_id": "main", **(config or {})}, client=bank, **kwargs)
        return instance

    return make, bank


OLD, NEW = "User works at Contoso", "User works at Fabrikam"


def _correct(instance, wrong=OLD, right=NEW, **extra):
    return json.loads(instance.handle_tool_call("hindsight_correct", {"wrong": wrong, "right": right, **extra}))[
        "result"
    ]


def _entries(instance):
    return instance._corrections.load()["entries"]


def test_correct_saves_first_with_the_old_tags_then_retires_every_copy(memory, judge):
    make, bank = memory
    instance = make({"retain_tags": "base"})
    bank.learn(OLD, tags=["case", "session:s1"])
    bank.learn("The user is employed by Contoso", doc="import-1", tags=["work"])
    bank.learn("User's sister works at Contoso")
    judge.wrong = ["The user is employed by Contoso"]
    result = _correct(instance)

    assert bank.valid() == ["User works at Fabrikam", "User's sister works at Contoso"]
    assert bank.calls.index("retain") < bank.calls.index("update")
    assert bank.retains[0]["items"][0]["tags"] == ["base", "case", "work"]
    assert "Retired 2 stored fact(s)" in result
    instance.shutdown()


@pytest.mark.parametrize("status", [400, 422])
def test_a_refused_save_leaves_the_old_fact(memory, status):
    make, bank = memory
    instance = make()
    bank.learn(OLD)
    bank.refuse_retain = status
    assert "Failed to correct memory" in instance.handle_tool_call("hindsight_correct", {"wrong": OLD, "right": NEW})
    assert bank.valid() == [OLD]
    assert _entries(instance) == []
    instance.shutdown()


def test_a_summary_leads_to_its_source_and_a_mixed_fact_keeps_the_rest(memory, judge):
    make, bank = memory
    instance = make()
    source = bank.learn("User has a cat named Miso and plays the cello")
    bank.learn("The user has a cat, Miso", sources=[source.id])
    judge.mixed = {source.text: "User plays the cello"}
    result = json.loads(instance.handle_tool_call("hindsight_forget", {"what": "User has a cat named Miso"}))["result"]
    assert bank.valid() == ["User plays the cello"]
    assert not [f for f in bank.facts.values() if f.type == "observation"]
    assert "Took the wrong part out" in result
    instance.shutdown()


def test_every_summary_built_on_the_fact_goes(memory, judge):
    make, bank = memory
    instance = make()
    first, second = bank.learn(OLD), bank.learn("Contoso pays the user's salary", doc="import-2")
    for n in range(12):
        bank.learn(f"The user works at Contoso ({n})", sources=[first.id, second.id] if n % 2 else [second.id])
    judge.wrong = [second.text]
    _correct(instance)
    assert [f.text for f in bank.facts.values() if f.state == "valid"] == [NEW]
    instance.shutdown()


def test_a_rewrite_that_still_says_it_is_not_trusted(memory, judge):
    make, bank = memory
    instance = make()
    text = "User has a cat named Miso and plays the cello"
    bank.learn(text)
    judge.mixed = {text: "User plays the cello and has a cat named Miso"}
    result = json.loads(instance.handle_tool_call("hindsight_forget", {"what": "User has a cat named Miso"}))["result"]
    assert bank.valid() == [text]
    assert "Could not tell" in result
    instance.shutdown()


def test_without_the_model_only_exact_copies_go_and_ids_settle_the_rest(memory, judge):
    make, bank = memory
    instance = make()
    judge.available = False
    bank.learn(OLD)
    other = bank.learn("The user is employed by Contoso")
    result = _correct(instance)
    assert other.id in result and other.state == "valid"
    assert OLD not in bank.valid()
    # A made-up id (a line number from recall, say) does no harm, and the search still runs.
    missed = bank.learn(OLD)
    _correct(instance, ids=["1", other.id])
    assert other.state == missed.state == "invalidated"
    instance.shutdown()


def test_a_fact_formed_again_from_the_same_chat_is_retired(memory, judge):
    """#7893: a later save of a growing chat reads its last part again and forms the retired fact anew."""
    make, bank = memory
    instance = make()
    chat = instance._document_id
    bank.learn(OLD, doc=chat)
    _correct(instance)
    bank.learn(OLD, doc=chat)
    bank.learn("The user is a Contoso employee", doc=chat)
    bank.learn("User's sister works at Contoso", doc=chat)
    judge.wrong = ["The user is a Contoso employee"]
    assert instance._corrections_pass()
    assert bank.valid() == ["User works at Fabrikam", "User's sister works at Contoso"]
    instance.shutdown()


def test_another_clients_later_fact_is_left_alone(memory, judge):
    make, bank = memory
    instance = make({"recall_types": "world"})
    bank.learn(OLD, doc="import-1")
    judge.wrong = ["User is back at Contoso"]
    _correct(instance)
    bank.learn(OLD, doc="other-client-7")
    bank.learn("User is back at Contoso", doc="other-client-7")
    instance._corrections_pass()
    assert bank.valid() == sorted(["User is back at Contoso", NEW, OLD])
    # Recall does not hide or doubt it either.
    later = [r.text for r in instance._recall("work")]
    assert OLD in later and "User is back at Contoso" in later
    instance.shutdown()


@pytest.mark.parametrize(
    ("added", "restated", "survives"), [("", False, False), (" I work at Contoso again", True, True)]
)
def test_another_clients_document_read_again(memory, judge, added, restated, survives):
    """Its old words do not bring the fact back; the user's new ones in it do."""
    make, bank = memory
    instance = make()
    bank.learn(OLD, doc="import-1")
    _correct(instance)
    bank.texts["import-1"] += added + " and unrelated words"
    judge.restated = restated
    bank.learn(OLD, doc="import-1")
    instance._corrections_pass()
    assert (OLD in bank.valid()) is survives
    instance.shutdown()


def test_the_user_stating_it_again_wins(memory, judge):
    make, bank = memory
    instance = make({"auto_retain": False})
    chat = instance._document_id
    bank.learn(OLD, doc=chat)
    _correct(instance)
    instance.on_turn_start(2, "I went back to Contoso, I work there again")
    judge.available = False  # nobody can tell yet: nothing may be retired meanwhile
    instance.sync_turn("I went back to Contoso, I work there again", "Noted")
    bank.learn(OLD, doc=chat)
    instance._corrections_pass()
    assert OLD in bank.valid()
    judge.available, judge.restated = True, True
    instance._corrections_pass()
    assert _entries(instance) == [] and OLD in bank.valid()
    instance.shutdown()


def test_correcting_back_ends_the_first_correction(memory, judge):
    make, bank = memory
    instance = make()
    bank.learn(OLD)
    _correct(instance)
    judge.restated = True
    _correct(instance, wrong=NEW, right=OLD)
    assert [(e["wrong"], e["right"]) for e in _entries(instance)] == [(NEW, OLD)]
    instance._corrections_pass()
    assert bank.valid() == [OLD]
    instance.shutdown()


def test_server_down_is_queued_and_applied_by_the_next_process(memory):
    make, bank = memory
    instance = make()
    bank.learn(OLD)
    bank.down = True
    assert "cannot be reached" in _correct(instance)
    assert bank.valid() == [OLD]
    instance.shutdown()
    bank.down = False
    later = make(session_id="session-2")
    later._corrections_pass()
    assert bank.valid() == [NEW]
    later.shutdown()


def test_recall_leads_with_a_fresh_correction_and_marks_what_may_be_old(memory):
    make, bank = memory
    instance = make({"recall_types": "world"})
    bank.learn(OLD)
    _correct(instance)
    past = datetime.now(timezone.utc) - timedelta(days=1)
    bank.learn("The user is a Contoso employee", doc="import-3", said=past)
    bank.learn(OLD, doc=instance._document_id)
    texts = [r.text for r in instance._recall("where do they work")]
    assert OLD not in texts
    assert any(t.startswith("The user is a Contoso employee [corrected by the user on") and NEW in t for t in texts)
    # The server has not reported it as learned: it is there all the same.
    del bank.facts[next(f.id for f in bank.facts.values() if f.text == NEW)]
    assert [r.text for r in instance._recall("where do they work")][0] == NEW
    assert NEW in instance._reflect("where do they work")
    instance.shutdown()


@pytest.mark.parametrize("mirror", [True, False])
def test_builtin_memory_edits_reach_the_bank(memory, judge, mirror):
    make, bank = memory
    instance = make({"mirror_builtin_memory": mirror})
    bank.learn(OLD)
    instance.on_turn_start(1, "No, I work at Fabrikam")
    judge.claims = [{"wrong": OLD, "right": NEW, "was_true": False}]
    instance.on_memory_write("replace", "user", "Works at Fabrikam", metadata={"previous_content": "Works at Contoso"})
    instance._corrections_pass()
    assert OLD not in bank.valid()
    assert (NEW in bank.valid()) is not mirror  # mirrored: the edited entry itself is the save
    instance.shutdown()
    assert any(r["items"][0]["content"] == "Works at Fabrikam" for r in bank.retains) is mirror


def test_tidying_builtin_memory_retires_nothing(memory, judge):
    make, bank = memory
    instance = make()
    bank.learn(OLD)
    instance.on_memory_write("remove", "user", "", metadata={"previous_content": "Works at Contoso"})
    instance._corrections_pass()
    assert bank.valid() == [OLD]
    assert instance._corrections.load()["inbox"] == []
    instance.shutdown()


def test_the_tool_names_builtin_entries_to_fix(memory, hermes_env):
    make, bank = memory
    instance = make()
    (hermes_env / "memories").mkdir()
    (hermes_env / "memories" / "USER.md").write_text("Likes tea\n§\nWorks at Contoso as a nurse", encoding="utf-8")
    result = _correct(instance)
    assert "- target user: Works at Contoso as a nurse" in result
    assert "Likes tea" not in result
    instance.shutdown()


def test_other_configured_banks_are_named_not_changed(memory):
    make, bank = memory
    instance = make({"recall_additional_banks": ["shared"]})
    assert "Only the primary bank main was changed" in _correct(instance)
    instance.shutdown()


def test_read_only_worker_changes_nothing(memory, monkeypatch):
    make, bank = memory
    instance = make(agent_context="kanban")
    assert not {"hindsight_correct", "hindsight_forget"} & {s["name"] for s in instance.get_tool_schemas()}
    assert "hindsight_correct" not in instance.system_prompt_block()
    assert "disabled" in _correct(instance)
    assert bank.calls == []
    instance.shutdown()


def test_the_record_is_private_and_a_broken_one_is_set_aside(memory):
    make, _ = memory
    instance = make()
    _correct(instance)
    path = instance._corrections.path
    assert path.stat().st_mode & 0o777 == 0o600
    path.write_text("{broken", encoding="utf-8")
    assert _entries(instance) == []
    assert list(path.parent.glob("corrections.unreadable-*"))
    instance.shutdown()


def test_background_passes_run_on_their_own(provider, judge, monkeypatch):
    monkeypatch.setattr(corrections, "_PASS_DELAYS", (0.0, 0.2))
    bank = FakeBank()
    instance, _ = provider({"bank_id": "main"}, client=bank)
    bank.learn(OLD, doc=instance._document_id)
    _correct(instance)
    bank.learn(OLD, doc=instance._document_id)
    instance._pass_thread.join(timeout=10)
    assert bank.valid() == [NEW]
    instance.shutdown()
