//! --tool-loop-guard in the reply loop: stop the engine at the first token that makes a held call a proven loop.
use super::*;
use crate::tool_loop::ToolLoopGuard;

impl Handler<'_> {
    pub(super) fn tool_loop_guard(&self, request: &Request) -> Option<ToolLoopGuard> {
        self.service.tool_loop_guard_active(request).then(ToolLoopGuard::default)
    }

    /// Read a token that the output already has. When the held call only repeats itself, cancel the job, so its slot is
    /// free for the retry or for another request, and give the event that ends the reply. The reply is cut, as at the
    /// token limit, because the arguments have no end.
    pub(super) fn end_tool_loop(
        &mut self,
        guard: &mut Option<ToolLoopGuard>,
        request: &Request,
        job: &JobRef,
        token: i64,
    ) -> Option<Dict> {
        let found = guard.as_mut()?.observe(self.out().held_call(), token)?;
        job.cancel();
        let count = self.out().ids.len();
        self.output.as_mut().expect("an output").looped = true;
        let line = metrics::tool_loop_guard_line(&self.wire.request_id(), request.stream, count, found, false);
        self.service.emit(&line);
        Some(dict! {"finish_reason" => "length"})
    }
}
