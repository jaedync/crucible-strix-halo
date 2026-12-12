"""Synthetic SQLite maintenance tickets and deterministic, independent Python oracles."""

import random
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from itertools import accumulate
from typing import NamedTuple

from tools import agent_soak


class Event(NamedTuple):
    id: int
    account: int
    cents: int
    day: int


PUBLIC = [Event(1, 2, 30, 1), Event(2, 1, -50, 3), Event(3, 2, 10, 3), Event(4, 3, 0, 2),
          Event(5, 1, 50, 5), Event(6, 3, -10, 1)]
FILTERS = (
    ("all events", lambda e: True),
    ("credits only (cents > 0)", lambda e: e.cents > 0),
    ("debits only (cents < 0)", lambda e: e.cents < 0),
    ("events on day 3 or later", lambda e: e.day >= 3),
)
REPORTS = (
    "Return account and total cents per account.",
    "Return day and event count per day.",
    "Return account and largest signed cents per account.",
    "Return day and total cents per day.",
    "Return account and number of distinct days per account.",
    "Return id and cents for the first three events by descending absolute cents. Break ties by ascending id.",
    "Return account and total cents per account. Include only accounts with at least two matching events.",
    "Return day, minimum cents and maximum cents per day.",
    "Return id and running total cents across all matching events in id order.",
    "Return account and largest id per account.",
)
MAX_BYTES = 8192
SQL_BUDGET = 50000


def _hidden():
    # Ties, gaps, zero values, empty results and out-of-order inserts distinguish plausible edits.
    yield []
    yield [Event(11, 2, -7, 3), Event(9, 2, 7, 2), Event(3, 1, 0, 3), Event(88, 3, -7, 4)]
    for seed in (197, 377, 853):
        rng = random.Random(seed)
        yield [Event(i, rng.randrange(1, 7), rng.randrange(-4, 5)*100, rng.randrange(1, 6))
               for i in rng.sample(range(1, 150), 32)]


def expected(report, selected):
    if report == 5:
        ranked = sorted(selected, key=lambda e: (-abs(e.cents), e.id))
        return [(e.id, e.cents) for e in ranked[:3]]
    if report == 8:
        ordered = sorted(selected)
        return list(zip((e.id for e in ordered), accumulate(e.cents for e in ordered), strict=True))
    groups = defaultdict(list)
    for event in selected:
        key = event.day if report in (1, 3, 7) else event.account
        groups[key].append(event)
    rows = []
    for key, events in sorted(groups.items()):
        values = [e.cents for e in events]
        if report == 6 and len(events) < 2:
            continue
        summaries = {0: (sum(values),), 1: (len(events),), 2: (max(values),), 3: (sum(values),),
                     4: (len({e.day for e in events}),), 6: (sum(values),), 7: (min(values), max(values)),
                     9: (max(e.id for e in events),)}
        rows.append((key, *summaries[report]))
    return rows


def _authorize(action, name, arg, _db, _source):
    # Model output is untrusted. Restrict it to expressions over one in-memory fixture.
    if action == sqlite3.SQLITE_SELECT or (action == sqlite3.SQLITE_READ and name == "events"):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and arg in {"abs", "sum", "count", "min", "max", "coalesce", "ifnull",
                                                    "row_number", "rank", "dense_rank", "total"}:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def query(sql, events):
    if not sql.strip() or len(sql.encode()) > MAX_BYTES:
        raise ValueError("Expected one short SELECT")
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("CREATE TABLE events(id INTEGER PRIMARY KEY, account INTEGER, cents INTEGER, day INTEGER)")
        db.executemany("INSERT INTO events VALUES(?,?,?,?)", events)
        db.execute("PRAGMA query_only=ON")
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_BYTES)
        db.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 16)
        db.setlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH, 40)
        db.setlimit(sqlite3.SQLITE_LIMIT_COMPOUND_SELECT, 8)
        db.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 0)
        db.set_authorizer(_authorize)
        db.set_progress_handler(lambda: 1, SQL_BUDGET)
        try:
            cursor = db.execute(sql)
            if not cursor.description:
                raise ValueError("Expected a query")
            return cursor.fetchmany(len(events)+2)
        except sqlite3.Error as err:
            raise ValueError("Invalid or over-budget SELECT") from err


@dataclass(frozen=True)
class Task:
    variant: int
    report: int

    @property
    def key(self):
        return f"{('new', 'fix', 'debug', 'review')[self.variant]}-{self.report:02d}"

    @property
    def paths(self):
        return ("report.sql", "audit.sql") if self.variant == 3 else ("report.sql",)

    def setup(self, root):
        if self.variant:
            (root / "report.sql").write_text("SELECT account, SUM(cents) FROM events GROUP BY account;")
        if self.variant == 3:
            (root / "audit.sql").write_text("SELECT COUNT(*), SUM(cents) FROM events;")

    def prompt(self):
        action = "Create" if self.variant == 0 else "Fix"
        text = (f"Ticket {self.key}. {action} report.sql. Schema: events(id INTEGER PRIMARY KEY, account INTEGER, "
                f"cents INTEGER, day INTEGER). Filter first: {FILTERS[self.variant][0]}. {REPORTS[self.report]} "
                "Sort groups by ascending key. Omit empty groups. Use one SQLite SELECT per file. "
                f"Public sample (id, account, cents, day): {[tuple(e) for e in PUBLIC]}.")
        if self.variant == 2:
            text += "\nBuild log:\n" + agent_soak.tool_result(390+self.report, 2048)
            text += "\nFailure: the report includes events of the wrong sign."
        if self.variant == 3:
            text += (" Fix audit.sql too. Return one row: count and total cents of EXCLUDED events. "
                     "Return zero for both columns if there are none.")
        return text

    def grade(self, root, *, public=False):
        if not all((root / path).is_file() for path in self.paths):
            return False
        sql = {path: (root / path).read_text() for path in self.paths}
        select = FILTERS[self.variant][1]
        try:
            for events in ([PUBLIC] if public else _hidden()):
                rows = expected(self.report, [e for e in events if select(e)])
                if query(sql["report.sql"], events) != rows:
                    return False
                if "audit.sql" in sql:
                    excluded = [e.cents for e in events if not select(e)]
                    if query(sql["audit.sql"], events) != [(len(excluded), sum(excluded))]:
                        return False
        except ValueError:
            return False
        return True

    def call(self, root, name, args):
        """Return validity and tool output. Only the visible example can reach the client."""
        if name == "test" and args == {}:
            return True, "Pass" if self.grade(root, public=True) else "Fail: check the public example."
        if not isinstance(args, dict) or args.get("path") not in self.paths:
            return False, "Use a file in the ticket."
        file = root / args["path"]
        if name == "read" and set(args) == {"path"}:
            return True, file.read_text() if file.exists() else "New file."
        if name == "write" and set(args) == {"path", "content"}:
            text = args["content"]
            if isinstance(text, str) and len(text.encode()) <= MAX_BYTES:
                file.write_text(text)
                return True, "Saved."
        return False, "Use read, write or test with the specified arguments."


def tasks():
    return [Task(variant, report) for variant in range(len(FILTERS)) for report in range(len(REPORTS))]
