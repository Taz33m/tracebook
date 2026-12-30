use serde::Serialize;

/// Source pins belong to a specific binary. Only complete pairs are emitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct SourceIdentity {
    revision: &'static str,
    snapshot_id: &'static str,
}

impl SourceIdentity {
    pub fn new(revision: &'static str, snapshot_id: &'static str) -> Result<Self, &'static str> {
        if revision.is_empty()
            || revision.trim() != revision
            || revision.chars().any(char::is_control)
        {
            return Err("candidate revision must be nonempty text without padding or controls");
        }
        if !snapshot_id.strip_prefix("sha256:").is_some_and(|digest| {
            digest.len() == 64
                && digest
                    .bytes()
                    .all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
        }) {
            return Err(
                "candidate snapshot_id must be sha256: followed by 64 lowercase hex digits",
            );
        }
        Ok(Self {
            revision,
            snapshot_id,
        })
    }

    /// Pass two `option_env!` results from the adapter binary. Omitting both
    /// keeps the original ready frame for ordinary comparisons.
    pub fn from_options(
        revision: Option<&'static str>,
        snapshot_id: Option<&'static str>,
    ) -> Result<Option<Self>, &'static str> {
        match (revision, snapshot_id) {
            (None, None) => Ok(None),
            (Some(revision), Some(snapshot_id)) => Self::new(revision, snapshot_id).map(Some),
            _ => Err("candidate revision and snapshot_id must be supplied together"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SNAPSHOT: &str =
        "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    #[test]
    fn ordinary_and_pinned_builds_are_distinct() {
        assert_eq!(SourceIdentity::from_options(None, None), Ok(None));
        let source = SourceIdentity::from_options(Some("release-v1"), Some(SNAPSHOT))
            .unwrap()
            .unwrap();
        assert_eq!(
            serde_json::to_value(source).unwrap(),
            serde_json::json!({
                "revision": "release-v1", "snapshot_id": SNAPSHOT
            })
        );
        assert!(SourceIdentity::from_options(None, Some(SNAPSHOT)).is_err());
        assert!(SourceIdentity::from_options(Some("rev"), None).is_err());
    }

    #[test]
    fn invalid_or_ambiguous_build_metadata_is_rejected() {
        for revision in ["", " ", " rev", "rev ", "a\nb", "a\0b"] {
            assert!(SourceIdentity::new(revision, SNAPSHOT).is_err());
        }
        for snapshot in [
            "sha256:",
            "abc",
            "sha256:0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef",
            "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdeg",
            "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0",
        ] {
            assert!(SourceIdentity::new("rev", snapshot).is_err());
        }
    }
}
