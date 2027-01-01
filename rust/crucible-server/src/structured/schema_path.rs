//! The place of a node in a schema document. Every node of a schema has one, and the checks look nodes up by it, so it is
//! one text and not a list of texts.

/// The JSON pointer of a node without the "#". The escapes keep a "/" of a name apart from the "/" before each token, so
/// two paths are equal only when their tokens are.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Path(String);

impl Path {
    /// The path that a local reference names.
    pub fn of_reference(reference: &str) -> Path {
        let mut path = Path::default();
        ref_tokens(reference).for_each(|token| path.push(&token));
        path
    }

    pub(super) fn bytes(&self) -> usize {
        self.0.len()
    }

    pub fn is_root(&self) -> bool {
        self.0.is_empty()
    }

    /// The pointer of an error message.
    pub fn pointer(&self) -> String {
        format!("#{}", self.0)
    }

    pub fn push(&mut self, token: &str) {
        self.0.push('/');
        if !token.bytes().any(|byte| matches!(byte, b'~' | b'/')) {
            return self.0.push_str(token);
        }
        for c in token.chars() {
            match c {
                '~' => self.0.push_str("~0"),
                '/' => self.0.push_str("~1"),
                c => self.0.push(c),
            }
        }
    }

    /// The path of the node at `tokens` below this one.
    pub fn join(&self, tokens: &[&str]) -> Path {
        let size = self.0.len() + tokens.iter().map(|token| token.len() + 1).sum::<usize>();
        let mut path = Path(String::with_capacity(size));
        path.0.push_str(&self.0);
        tokens.iter().for_each(|token| path.push(token));
        path
    }

    /// Run `visit` with this path changed to the node at `tokens` below it.
    pub fn below<T>(&mut self, tokens: &[&str], visit: impl FnOnce(&mut Path) -> T) -> T {
        let end = self.0.len();
        tokens.iter().for_each(|token| self.push(token));
        let result = visit(self);
        self.0.truncate(end);
        result
    }
}

/// schema_exact.ref_path: the tokens of a local reference, as tool_schema.resolve reads them.
pub fn ref_tokens(reference: &str) -> impl Iterator<Item = String> + '_ {
    let tokens = reference.get(2..).unwrap_or("").split('/');
    tokens.map(|token| if token.contains('~') { token.replace("~1", "/").replace("~0", "~") } else { token.to_string() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// schema_exact.pointer of a list of tokens.
    fn pointer(tokens: &[String]) -> String {
        tokens.iter().fold(String::from("#"), |out, token| {
            out + "/" + &token.replace('~', "~0").replace('/', "~1")
        })
    }

    fn tokens() -> impl Strategy<Value = Vec<String>> {
        prop::collection::vec("[/~01aé\\x00]{0,4}", 0..5)
    }

    fn path(tokens: &[String]) -> Path {
        Path::default().join(&tokens.iter().map(String::as_str).collect::<Vec<_>>())
    }

    proptest! {
        #[test]
        fn paths_are_equal_only_when_their_tokens_are(a in tokens(), b in tokens()) {
            prop_assert_eq!(path(&a) == path(&b), a == b);
            prop_assert_eq!(path(&a).is_root(), a.is_empty());
            prop_assert_eq!(path(&a).pointer(), pointer(&a));
        }

        #[test]
        fn a_reference_names_the_path_of_its_tokens(text in "[/~01ab]{0,8}") {
            let reference = format!("#/{text}");
            let tokens: Vec<String> =
                text.split('/').map(|token| token.replace("~1", "/").replace("~0", "~")).collect();
            prop_assert_eq!(ref_tokens(&reference).collect::<Vec<_>>(), tokens.clone());
            prop_assert_eq!(Path::of_reference(&reference), path(&tokens));
        }

        #[test]
        fn a_visit_below_a_path_leaves_the_path(a in tokens(), b in tokens()) {
            let mut at = path(&a);
            let below: Vec<&str> = b.iter().map(String::as_str).collect();
            prop_assert_eq!(at.below(&below, |at| at.clone()), path(&[&a[..], &b[..]].concat()));
            prop_assert_eq!(at, path(&a));
        }
    }
}
