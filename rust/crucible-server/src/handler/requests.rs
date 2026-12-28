//! GET /v1/requests and POST /v1/requests/{id}/cancel, and the place of each generation request in that list.
use super::*;
use crate::active_requests::{Accepted, Entry, Registration};

pub const REQUESTS_PATH: &str = "/v1/requests";
/// The access log names this route for each cancel. An ID in the path is client text.
pub const REQUEST_CANCEL_PATH: &str = "/v1/requests/{id}/cancel";
/// The code that proxies use for a caller that ended its own request.
const CLIENT_CLOSED_REQUEST: u16 = 499;

enum Route<'p> {
    List,
    /// The path part between "/v1/requests/" and "/cancel".
    Cancel(&'p str),
    Unknown,
}

fn route(path: &str) -> Option<Route<'_>> {
    if path == REQUESTS_PATH {
        return Some(Route::List);
    }
    let rest = path.strip_prefix(REQUESTS_PATH)?.strip_prefix('/')?;
    // With more parts after "/cancel", the whole rest is the ID, and it is malformed.
    let id = rest.strip_suffix("/cancel").or_else(|| rest.contains("/cancel/").then_some(rest));
    Some(id.map_or(Route::Unknown, Route::Cancel))
}

/// The name of a path in the access log, without client text.
pub(crate) fn logged_path(path: &str) -> &str {
    match route(path) {
        Some(Route::Cancel(_)) => REQUEST_CANCEL_PATH,
        _ if LOGGED_PATHS.contains(&path) => path,
        _ => "<other>",
    }
}

/// A path has one form for each ID, so signs, leading zeros and escapes are errors.
fn request_id(text: &str) -> Result<u64, ApiError> {
    let plain = text.bytes().all(|b| b.is_ascii_digit()) && !text.starts_with('0');
    let id = plain.then(|| text.parse().ok()).flatten();
    id.ok_or_else(|| ApiError::param("The request ID must be a positive integer from GET /v1/requests.", "id"))
}

/// What the handler of a request, a choice or a branch tells the list.
#[derive(Default)]
pub(super) struct Tracked<'s> {
    /// The handler of the whole request has it, and decides its end. A choice or a branch only reports.
    registration: Option<Registration<'s>>,
    entry: Option<Arc<Entry>>,
    /// The tokens of this handler that the entry has.
    counted: usize,
    /// The scheduler knows the ID, so the first job can take it.
    reserved: bool,
    /// The client rate-limit permit goes back before the final reply bytes, or when the handler unwinds.
    permit: std::sync::Mutex<Option<crate::service::ClientPermit<'s>>>,
    /// Set once `do_post` has run its explicit job-cancellation loop.
    jobs_stopped: bool,
}

impl Drop for Tracked<'_> {
    fn drop(&mut self) {
        self.release_permit();
        if let Some(registration) = self.registration.take() {
            let entry = registration.entry().clone();
            drop(registration);
            if !self.jobs_stopped && !entry.is_cancelled() {
                entry.cancel_jobs();
            }
        }
    }
}

impl<'s> Tracked<'s> {
    /// For a choice or a branch of the request.
    pub(super) fn part_of(entry: Option<Arc<Entry>>) -> Self {
        Tracked {
            registration: None,
            entry,
            counted: 0,
            reserved: false,
            permit: std::sync::Mutex::new(None),
            jobs_stopped: false,
        }
    }

    pub(super) fn set_permit(&mut self, permit: Option<crate::service::ClientPermit<'s>>) {
        *self.permit.lock().unwrap_or_else(|e| e.into_inner()) = permit;
    }

    pub(super) fn release_permit(&self) {
        drop(self.permit.lock().unwrap_or_else(|e| e.into_inner()).take());
    }

    pub(super) fn finish(&mut self) {
        self.jobs_stopped = true;
        *self = Default::default();
    }

    pub(super) fn entry(&self) -> Option<Arc<Entry>> {
        self.entry.clone()
    }

    pub(super) fn add(&self, job: &JobRef) {
        if let Some(entry) = &self.entry {
            entry.add(job);
        }
    }

    pub(super) fn set_prompt_tokens(&self, count: usize) {
        if let Some(entry) = &self.entry {
            entry.set_prompt_tokens(count);
        }
    }

    pub(super) fn count(&mut self, tokens: usize) {
        if let Some(entry) = self.entry.as_ref().filter(|_| tokens != self.counted) {
            entry.add_completion_tokens(tokens as i64 - self.counted as i64);
            self.counted = tokens;
        }
    }

    /// Keep tokens that the model did not make out of the number of the entry. The output has them, so count() adds them.
    pub(super) fn leave_out(&self, tokens: usize) {
        if let Some(entry) = &self.entry {
            entry.add_completion_tokens(-(tokens as i64));
        }
    }

    /// An error after a cancel through the API. It ends the request as a client that leaves does.
    pub(super) fn check(&self) -> Res<()> {
        match &self.entry {
            Some(entry) if entry.is_cancelled() => Err(Fail::Gone("CancelledError")),
            _ => Ok(()),
        }
    }

    /// Give the first job the ID of the request. No job starts after a cancel.
    pub(super) fn start(&self, options: &mut Dict) -> Res<()> {
        self.check()?;
        if let Some(entry) = self.entry.as_ref().filter(|_| self.reserved) {
            options.insert("request_id".into(), crate::sched::batch::id_value(entry.id()));
        }
        Ok(())
    }

    /// Call it before the end of the reply goes out. After Ok, no cancel can reach the request.
    pub(super) fn settle(&self) -> Res<()> {
        self.release_permit();
        match &self.registration {
            Some(registration) if registration.settle() => Ok(()),
            _ => self.check(),
        }
    }
}

impl<'s> Handler<'s> {
    /// Put an accepted request in the list.
    pub(super) fn track(&mut self, path: &str, request: &Request) {
        let id = self.service.backend.reserve_request_id();
        let registration = self.service.active_requests.register(Accepted {
            id,
            endpoint: LOGGED_PATHS.into_iter().find(|known| *known == path).unwrap_or("<other>"),
            streamed: request.stream,
            choices: request.choice_seeds.len().max(1),
            client_request_id: self.client_request_id(),
        });
        let entry = Some(registration.entry().clone());
        let permit = self.tracked.permit.lock().unwrap_or_else(|e| e.into_inner()).take();
        self.tracked.jobs_stopped = true;
        self.tracked = Tracked {
            registration: Some(registration),
            entry,
            counted: 0,
            reserved: id.is_some(),
            permit: std::sync::Mutex::new(permit),
            jobs_stopped: false,
        };
    }

    /// The caller left, or an API call cancelled the request.
    pub(super) fn caller_gone(&mut self) -> bool {
        self.tracked.check().is_err() || self.wire.conn.client_gone()
    }

    /// The API cancelled this request. fail: the error that stopped its handler.
    pub(super) fn end_cancelled(&mut self, fail: Fail, started: bool) -> Res<()> {
        self.wire.close_connection = true;
        if let Some(entry) = self.tracked.entry() {
            let (id, tokens) = (crate::sched::batch::id_value(entry.id()), entry.completion_tokens());
            let crid = self.wire.client_request_id.clone();
            self.service.emit(&metrics::api_cancel_line(&id, tokens, started, crid.as_deref()));
        }
        // A remote prefill that the cancel stopped ends as a broken pipe. Any other surprise is a bug to report.
        if matches!(&fail, Fail::Unexpected { kind, .. } if kind != "BrokenPipeError") {
            return Err(fail);
        }
        let error =
            ApiError::status("The request was cancelled.", CLIENT_CLOSED_REQUEST).with_code("request_cancelled");
        // The caller can be gone too; never emit a second status line after response headers started.
        let _ = if started {
            self.stream_error(&error)
        } else if !self.wire.response_started {
            let body = self.error_body(&error);
            self.wire.send_json(error.status, &body, &[])
        } else {
            Ok(())
        };
        Ok(())
    }

    pub(super) fn is_requests_route(&self) -> bool {
        route(self.req.path.split('?').next().unwrap_or("")).is_some()
    }

    /// Answer the two routes, for each method.
    pub(super) fn serve_requests_route(&mut self) -> Res<()> {
        if self.req.command == "GET" {
            self.request_read();
        }
        match self.requests_reply() {
            Ok(body) => {
                self.wire.send_json(200, &Value::Dict(body), &[("Cache-Control".into(), "no-store".into())])?;
                self.discard_sent_body();
                Ok(())
            }
            Err(error) => {
                self.send_api_error(error, false);
                Ok(())
            }
        }
    }

    fn requests_reply(&mut self) -> Result<Dict, ApiError> {
        self.local_host()?;
        self.authorize()?;
        self.reject_transfer_encoding()?;
        let target = self.req.path.clone();
        let (path, query) = target.split_once('?').unwrap_or((&target, ""));
        let not_found = || ApiError::status("This endpoint is not supported.", 404);
        let route = route(path).ok_or_else(not_found)?;
        let method = match route {
            Route::List => "GET",
            Route::Cancel(_) => "POST",
            Route::Unknown => return Err(not_found()),
        };
        if self.req.command != method {
            let mut error = ApiError::status(format!("Use {method} for this endpoint."), 405);
            error.headers = vec![("Allow".into(), method.into())];
            return Err(error);
        }
        if !query.is_empty() {
            return Err(ApiError::new("This endpoint takes no query parameters."));
        }
        let Route::Cancel(id) = route else {
            return Ok(dict! {"object" => "list", "data" => self.service.active_requests.list()});
        };
        let id = request_id(id)?;
        self.same_origin()?;
        if !self.service.active_requests.cancel(id) {
            return Err(ApiError::status("No unfinished request has this ID.", 404).with_code("request_not_found"));
        }
        Ok(dict! {"id" => id, "status" => "cancelled"})
    }

    /// A web page can send a POST without a body to any server, and the browser asks for no permission. The browser
    /// names the page in Origin. IDs are easy to guess, so a page of another site must not cancel requests here.
    fn same_origin(&self) -> Result<(), ApiError> {
        let headers = self.headers();
        let host = headers.get("Host").unwrap_or("").trim();
        let own = |origin: &&str| origin.split_once("://").is_some_and(|(_, site)| site.eq_ignore_ascii_case(host));
        if headers.get_all("Origin").iter().all(own) {
            return Ok(());
        }
        Err(ApiError::status("A page of another origin cannot cancel a request.", 403))
    }
}
