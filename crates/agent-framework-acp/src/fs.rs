//! File access the client can offer the agent (`fs/read_text_file`,
//! `fs/write_text_file`).
//!
//! Optional: most coding agents read and write the workspace themselves.
//! Offering it lets the host see, and serve, the agent's view of files that
//! are open in an editor with unsaved changes. Editor buffers stay in the
//! host; [`RootedFileSystem`] serves the disk under one root.

use std::path::{Component, Path, PathBuf};

use async_trait::async_trait;

use crate::error::RpcError;
use crate::schema::error_codes;

/// Serves the agent's file requests.
#[async_trait]
pub trait FileSystemAccess: Send + Sync {
    /// Whether `fs/read_text_file` is answered.
    fn can_read(&self) -> bool {
        true
    }

    /// Whether `fs/write_text_file` is answered.
    fn can_write(&self) -> bool {
        false
    }

    /// Read a text file, optionally from a 1-based `line` and for `limit`
    /// lines.
    async fn read_text_file(
        &self,
        session_id: &str,
        path: &Path,
        line: Option<u32>,
        limit: Option<u32>,
    ) -> Result<String, RpcError>;

    /// Write a text file.
    async fn write_text_file(
        &self,
        session_id: &str,
        path: &Path,
        content: &str,
    ) -> Result<(), RpcError> {
        let _ = (session_id, path, content);
        Err(RpcError::method_not_found("fs/write_text_file"))
    }
}

/// The disk under one directory. Paths must be absolute (as the protocol
/// requires) and resolve inside the root; `..` components, symlinks that
/// lead out of it and symlinks to nothing are refused.
///
/// Paths are checked when the request arrives. A process that can change
/// the workspace at the same time could still swap a checked directory for
/// a link before the file is opened; this guards against what the agent
/// asks for, not against a concurrent attacker on the same disk.
#[derive(Debug, Clone)]
pub struct RootedFileSystem {
    root: PathBuf,
    writable: bool,
}

impl RootedFileSystem {
    /// Read-only access under `root`.
    pub fn read_only(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            writable: false,
        }
    }

    /// Read and write access under `root`.
    pub fn read_write(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            writable: true,
        }
    }

    fn resolve(&self, path: &Path) -> Result<PathBuf, RpcError> {
        if !path.is_absolute() {
            return Err(RpcError::invalid_params("paths must be absolute"));
        }
        if path.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err(RpcError::invalid_params("paths must not contain `..`"));
        }
        let root = self
            .root
            .canonicalize()
            .map_err(|e| RpcError::internal(format!("the root is unavailable: {e}")))?;
        // Resolve symlinks through the deepest entry that exists, so a new
        // file is checked by where its directory really is. An entry counts
        // as existing even when it is a symlink to nothing: such a link is
        // refused rather than written through, since its target could be
        // anywhere.
        let mut existing = path.to_path_buf();
        let mut rest = Vec::new();
        while existing.symlink_metadata().is_err() {
            match (existing.file_name(), existing.parent()) {
                (Some(name), Some(parent)) => {
                    rest.push(name.to_os_string());
                    existing = parent.to_path_buf();
                }
                _ => break,
            }
        }
        let dangling = existing
            .symlink_metadata()
            .is_ok_and(|m| m.file_type().is_symlink())
            && !existing.exists();
        if dangling {
            return Err(RpcError::invalid_params(format!(
                "{} is a symlink to nothing",
                existing.display()
            )));
        }
        let mut resolved = existing
            .canonicalize()
            .map_err(|e| RpcError::new(error_codes::RESOURCE_NOT_FOUND, e.to_string()))?;
        for part in rest.into_iter().rev() {
            resolved.push(part);
        }
        if !resolved.starts_with(&root) {
            return Err(RpcError::invalid_params(format!(
                "{} is outside the workspace",
                path.display()
            )));
        }
        Ok(resolved)
    }
}

#[async_trait]
impl FileSystemAccess for RootedFileSystem {
    fn can_write(&self) -> bool {
        self.writable
    }

    async fn read_text_file(
        &self,
        _session_id: &str,
        path: &Path,
        line: Option<u32>,
        limit: Option<u32>,
    ) -> Result<String, RpcError> {
        let resolved = self.resolve(path)?;
        let text = tokio::fs::read_to_string(&resolved)
            .await
            .map_err(|e| RpcError::new(error_codes::RESOURCE_NOT_FOUND, e.to_string()))?;
        if line.is_none() && limit.is_none() {
            return Ok(text);
        }
        let skip = line.map(|l| l.saturating_sub(1) as usize).unwrap_or(0);
        let take = limit.map(|l| l as usize).unwrap_or(usize::MAX);
        Ok(text.split_inclusive('\n').skip(skip).take(take).collect())
    }

    async fn write_text_file(
        &self,
        _session_id: &str,
        path: &Path,
        content: &str,
    ) -> Result<(), RpcError> {
        if !self.writable {
            return Err(RpcError::method_not_found("fs/write_text_file"));
        }
        let resolved = self.resolve(path)?;
        tokio::fs::write(&resolved, content)
            .await
            .map_err(|e| RpcError::internal(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn refuses_paths_outside_the_root() {
        let root = std::env::temp_dir().join(format!("af-acp-fs-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("a.txt"), "one\ntwo\nthree\n").unwrap();
        let fs = RootedFileSystem::read_write(&root);
        assert_eq!(
            fs.read_text_file("s", &root.join("a.txt"), Some(2), Some(1))
                .await
                .unwrap(),
            "two\n"
        );
        assert!(fs
            .read_text_file("s", &root.join("../etc/passwd"), None, None)
            .await
            .is_err());
        assert!(fs
            .read_text_file("s", Path::new("/etc/hostname"), None, None)
            .await
            .is_err());
        assert!(fs
            .read_text_file("s", Path::new("relative.txt"), None, None)
            .await
            .is_err());
        fs.write_text_file("s", &root.join("new.txt"), "x")
            .await
            .unwrap();
        assert_eq!(std::fs::read_to_string(root.join("new.txt")).unwrap(), "x");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("/tmp", root.join("escape")).unwrap();
            assert!(fs
                .write_text_file("s", &root.join("escape/x.txt"), "x")
                .await
                .is_err());

            // A link to a file that does not exist yet, outside the root.
            let outside =
                std::env::temp_dir().join(format!("af-acp-fs-outside-{}", uuid::Uuid::new_v4()));
            std::os::unix::fs::symlink(&outside, root.join("dangling")).unwrap();
            let refused = fs
                .write_text_file("s", &root.join("dangling"), "x")
                .await
                .unwrap_err();
            assert!(refused.message.contains("symlink to nothing"), "{refused}");
            assert!(!outside.exists());
            assert!(fs
                .read_text_file("s", &root.join("dangling"), None, None)
                .await
                .is_err());

            // A link inside the root to an existing file still works.
            std::os::unix::fs::symlink(root.join("a.txt"), root.join("alias")).unwrap();
            fs.write_text_file("s", &root.join("alias"), "via link")
                .await
                .unwrap();
            assert_eq!(
                std::fs::read_to_string(root.join("a.txt")).unwrap(),
                "via link"
            );
        }
    }
}
