//! `HeadTokenizer` probes for prefix marks. They render the checkpoint prompt without
//! `--system-prompt-file`, so turn telemetry stays independent of the injected text.
use super::*;
use crate::sched::prefix_marks::HeadTokenizer;

impl HeadTokenizer for NativeTokenizer {
    fn render_template(&self, messages: &[Value], request: &Request) -> Result<String, String> {
        match &self.kind {
            Kind::Qwen4 { .. } | Kind::DeepseekV41 { .. } | Kind::NemoChonk { .. } => {
                let mut r = request.clone();
                r.tools = vec![];
                r.render_tools = None;
                r.tool_choice = Value::str("auto");
                self.render_prompt_parts_with(&r, false, Some(&ProbeChat::of(messages)), None)
                    .map(|(t, _)| t)
                    .map_err(|e| format!("{e:?}"))
            }
            Kind::Hf { template, .. } => {
                let opts = RenderOptions {
                    enable_thinking: request.enable_thinking,
                    reasoning_effort: request.reasoning_effort.clone(),
                    tools: vec![],
                    tool_choice: Value::str("auto"),
                    add_generation_prompt: false,
                    preserve_thinking: request.preserve_thinking,
                    effort_word: request.effort_word.clone(),
                };
                let messages = self.split_replies(messages.iter().map(Cow::Borrowed).collect(), request);
                let messages = messages.into_iter().map(Cow::into_owned).collect();
                template.render_owned(messages, &opts, false).map_err(|e| e.to_string())
            }
        }
    }

    fn render_prompt(&self, request: &Request, messages: &[Value]) -> Result<(String, Value), String> {
        self.render_prompt_parts_with(request, false, Some(&ProbeChat::of(messages)), None)
            .map(|(t, r)| (t, restore_to_value(&r)))
            .map_err(|e| format!("{e:?}"))
    }

    fn encode_prompt(&self, text: &str, restore: &Value) -> Result<Vec<i64>, String> {
        let restore = value_to_restore(restore);
        let bytes = crucible_chat::content::restored_len(text, &restore);
        let _permit = self.admit_encoding(bytes).map_err(|e| format!("{e:?}"))?;
        self.encode_prompt_text(text, &restore).map_err(|e| e.to_string())
    }
}
