/// The accept loop of the HTTP listener at the limit of open files. The places are in rust/crucible-server/src, with the
/// lines at the syncCommit of acceptLoop.fv.json.
/// Linux takes the new file number before it takes the connection, so a failed accept leaves the connection in the
/// backlog, and the next poll returns at once.
module acceptLoop {
  pure val CLIENTS = 3
  pure val OUTAGES = 3 // how many times the files run out

  var pc: str // the step that the loop makes next
  var backlog: int // connections that the kernel holds
  var clients: int // connections that can still come
  var full: bool // no file number is free
  var outages: int
  var quiet: bool // the last log line is younger than ACCEPT_LOG_SECONDS
  var spins: int // ghost: failed calls since the last sleep
  var said: bool // ghost: the last failed call wrote a line, or its interval had one
  var lines: int // ghost: the lines of this interval

  action init = all {
    pc' = "poll", backlog' = 0, clients' = CLIENTS, full' = false, outages' = OUTAGES, quiet' = false, spins' = 0,
    said' = true, lines' = 0,
  }
  action world = all { clients' = clients, full' = full, outages' = outages }
  action ghosts = all { spins' = spins, said' = said, lines' = lines }

  // listener.rs:550-573 (Server::serve): poll() with a limit of POLL_MS. Without a connection, it ends at the limit and
  // the loop starts again.
  action poll = all {
    pc == "poll",
    pc' = if (backlog > 0) "accept" else "poll",
    backlog' = backlog,
    quiet' = quiet,
    world,
    ghosts,
  }
  // listener.rs:550-573 (Server::serve), listener.rs:479-481 (leaves_in_backlog), listener.rs:490-498
  // (AcceptFailures::must_wait).
  action accept = {
    val logs = not(quiet)
    val after = "sleep"
    all {
      pc == "accept",
      world,
      if (full) all {
        pc' = after,
        backlog' = backlog,
        quiet' = (quiet or logs),
        spins' = if (spins < 2) spins + 1 else spins,
        said' = (quiet or logs),
        lines' = if (logs and lines < 2) lines + 1 else lines,
      } else all {
        // The connection, or an error that took it out of the backlog.
        pc' = "poll",
        backlog' = backlog - 1,
        quiet' = quiet,
        spins' = 0,
        said' = said,
        lines' = lines,
      },
    }
  }
  // listener.rs:550-573 (Server::serve): the sleep of POLL_MS ends.
  action wake = all {
    pc == "sleep",
    pc' = "poll",
    backlog' = backlog,
    quiet' = quiet,
    spins' = 0,
    said' = said,
    lines' = lines,
    world,
  }

  action keepLoop = all { pc' = pc, ghosts }
  // The clients and the other files of the process. No line of the server makes these three steps.
  action connect = all {
    clients > 0, clients' = clients - 1, backlog' = backlog + 1, full' = full, outages' = outages, quiet' = quiet, keepLoop,
  }
  action fill = all {
    not(full), outages > 0, full' = true, outages' = outages - 1, clients' = clients, backlog' = backlog, quiet' = quiet,
    keepLoop,
  }
  action drain = all {
    full, full' = false, clients' = clients, backlog' = backlog, outages' = outages, quiet' = quiet, keepLoop,
  }
  // listener.rs:490-498 (AcceptFailures::must_wait): ACCEPT_LOG_SECONDS pass.
  action intervalEnds = all {
    quiet, quiet' = false, lines' = 0, pc' = pc, backlog' = backlog, spins' = spins, said' = said, world,
  }

  action loop = any { poll, accept, wake }
  action step = any { loop, connect, fill, drain, intervalEnds }

  /// Between two failed calls, the loop sleeps.
  val noSpin = spins <= 1
  /// A failed call has a log line in its interval.
  val failureHasLine = said
  /// An interval has one line at most.
  val oneLineEach = lines <= 1

  /// The loop takes each connection after the files are back.
  temporal backlogEmpties = (weakFair(loop, (pc, backlog, clients, full, outages, quiet, spins, said, lines)) and
    eventually(always(not(full)))) implies always(backlog > 0 implies eventually(backlog == 0))
}
