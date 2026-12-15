//! The run journal; see [`RunJournal`].

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::candidate::CandidateId;
use crate::route::Selection;

/// How an attempt ended.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum AttemptOutcome {
    /// The work is done (and, if the host verifies, verified).
    Succeeded,
    /// The work failed.
    Failed {
        /// Why.
        reason: String,
    },
}

/// Where an attempt stands.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum AttemptState {
    /// Started and not finished.
    Started,
    /// Finished.
    Finished {
        /// How.
        outcome: AttemptOutcome,
    },
    /// Given up on after an interruption.
    Abandoned {
        /// Why.
        reason: String,
    },
}

/// One attempt at a run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Attempt {
    /// Its number within the run, from 1.
    pub number: u32,
    /// The candidate it ran on.
    pub candidate: CandidateId,
    /// The selection that chose it.
    pub selection_id: String,
    /// Where it stands.
    pub state: AttemptState,
    /// Digests of the edits it applied, in the order claimed.
    #[serde(default)]
    pub edits: Vec<String>,
}

/// What the journal knows about a run on recovery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Recovery {
    /// No attempt was recorded.
    Fresh,
    /// An attempt succeeded: the run is done.
    Settled {
        /// The attempt.
        attempt: Attempt,
    },
    /// An attempt started and never finished; its edits may have landed.
    Interrupted {
        /// The attempt.
        attempt: Attempt,
    },
    /// Every attempt failed or was abandoned.
    Failed {
        /// The attempts.
        attempts: Vec<Attempt>,
    },
}

/// The answer to [`RunJournal::claim_edit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditClaim {
    /// First time: apply it.
    Claimed,
    /// The run already applied it under attempt `attempt`: do not apply it
    /// again.
    AlreadyApplied {
        /// The attempt that applied it.
        attempt: u32,
    },
}

/// Why the journal refused.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum JournalError {
    /// Reading or writing the journal failed.
    #[error("run journal i/o: {0}")]
    Io(#[from] io::Error),
    /// The journal on disk could not be read.
    #[error("run journal is unreadable: {0}")]
    Corrupt(#[from] serde_json::Error),
    /// The run already succeeded.
    #[error("run {run_id} already succeeded under attempt {attempt}")]
    AlreadySettled {
        /// The run.
        run_id: String,
        /// The attempt that succeeded.
        attempt: u32,
    },
    /// An attempt is still open; finish or abandon it first.
    #[error("run {run_id} has attempt {attempt} still open")]
    AttemptOpen {
        /// The run.
        run_id: String,
        /// The open attempt.
        attempt: u32,
    },
    /// No such attempt, or it is no longer open.
    #[error("run {run_id} has no open attempt {attempt}")]
    NotOpen {
        /// The run.
        run_id: String,
        /// The attempt asked for.
        attempt: u32,
    },
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Document {
    version: u32,
    runs: BTreeMap<String, Vec<Attempt>>,
}

/// Attempts and applied edits per run, so recovery never repeats work that
/// already happened.
///
/// A coding run that edits a workspace is not safe to replay blindly: if the
/// process dies after an edit landed but before the run was marked done, a
/// naive retry applies the edit twice. The journal records each attempt and
/// each edit it applies, keyed by run, and is written through to disk after
/// every change. On restart, [`RunJournal::recover`] says what is known:
///
/// * [`Recovery::Settled`]: an attempt succeeded. Use its result; do not
///   route or run again.
/// * [`Recovery::Interrupted`]: an attempt started and never finished. Its
///   recorded edits may be in the workspace. [`abandon`](RunJournal::abandon)
///   it before starting another, which then reroutes away from the same
///   candidate if the host wishes.
/// * [`Recovery::Failed`] / [`Recovery::Fresh`]: nothing settled; route as
///   usual.
///
/// Before applying an edit, claim it with [`RunJournal::claim_edit`]: an
/// edit the run already applied, under any attempt, is refused.
#[derive(Debug)]
pub struct RunJournal {
    path: Option<PathBuf>,
    doc: Document,
}

impl RunJournal {
    /// A journal kept only in memory (tests, or hosts with their own
    /// persistence).
    pub fn in_memory() -> Self {
        Self {
            path: None,
            doc: Document {
                version: 1,
                ..Document::default()
            },
        }
    }

    /// The journal at `path`, created on first write.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, JournalError> {
        let path = path.as_ref().to_path_buf();
        let doc = match fs::read(&path) {
            Ok(bytes) => serde_json::from_slice(&bytes)?,
            Err(e) if e.kind() == io::ErrorKind::NotFound => Document {
                version: 1,
                ..Document::default()
            },
            Err(e) => return Err(e.into()),
        };
        Ok(Self {
            path: Some(path),
            doc,
        })
    }

    /// What is known about `run_id`.
    pub fn recover(&self, run_id: &str) -> Recovery {
        let Some(attempts) = self.doc.runs.get(run_id).filter(|a| !a.is_empty()) else {
            return Recovery::Fresh;
        };
        if let Some(done) = attempts.iter().find(|a| {
            matches!(
                a.state,
                AttemptState::Finished {
                    outcome: AttemptOutcome::Succeeded
                }
            )
        }) {
            return Recovery::Settled {
                attempt: done.clone(),
            };
        }
        if let Some(open) = attempts.iter().find(|a| a.state == AttemptState::Started) {
            return Recovery::Interrupted {
                attempt: open.clone(),
            };
        }
        Recovery::Failed {
            attempts: attempts.clone(),
        }
    }

    /// The candidates this run has tried, with how each attempt ended, for
    /// [`Router::route_excluding`](crate::Router::route_excluding).
    pub fn tried(&self, run_id: &str) -> Vec<(CandidateId, String)> {
        self.doc
            .runs
            .get(run_id)
            .into_iter()
            .flatten()
            .map(|a| {
                let detail = match &a.state {
                    AttemptState::Started => format!("attempt {} still open", a.number),
                    AttemptState::Finished {
                        outcome: AttemptOutcome::Succeeded,
                    } => format!("attempt {} succeeded", a.number),
                    AttemptState::Finished {
                        outcome: AttemptOutcome::Failed { reason },
                    } => format!("attempt {} failed: {reason}", a.number),
                    AttemptState::Abandoned { reason } => {
                        format!("attempt {} abandoned: {reason}", a.number)
                    }
                };
                (a.candidate.clone(), detail)
            })
            .collect()
    }

    /// Every edit the run has applied, under any attempt.
    pub fn applied_edits(&self, run_id: &str) -> BTreeSet<String> {
        self.doc
            .runs
            .get(run_id)
            .into_iter()
            .flatten()
            .flat_map(|a| a.edits.iter().cloned())
            .collect()
    }

    /// Start an attempt on the candidate `selection` chose. Refused when the
    /// run already succeeded or has an attempt still open.
    pub fn begin(&mut self, selection: &Selection) -> Result<u32, JournalError> {
        let run_id = selection.run_id.clone();
        match self.recover(&run_id) {
            Recovery::Settled { attempt } => {
                return Err(JournalError::AlreadySettled {
                    run_id,
                    attempt: attempt.number,
                })
            }
            Recovery::Interrupted { attempt } => {
                return Err(JournalError::AttemptOpen {
                    run_id,
                    attempt: attempt.number,
                })
            }
            Recovery::Fresh | Recovery::Failed { .. } => {}
        }
        self.commit(|doc| {
            let attempts = doc.runs.entry(run_id).or_default();
            let number = attempts.len() as u32 + 1;
            attempts.push(Attempt {
                number,
                candidate: selection.chosen.clone(),
                selection_id: selection.id.clone(),
                state: AttemptState::Started,
                edits: Vec::new(),
            });
            Ok(number)
        })
    }

    /// Claim the edit with `digest` (see [`edit_digest`]) for an open
    /// attempt. Refuses, without recording anything, an edit the run already
    /// applied. On an error nothing is claimed, so the edit must not be
    /// applied; claiming it again later is safe.
    pub fn claim_edit(
        &mut self,
        run_id: &str,
        attempt: u32,
        digest: &str,
    ) -> Result<EditClaim, JournalError> {
        let not_open = || JournalError::NotOpen {
            run_id: run_id.into(),
            attempt,
        };
        let attempts = self.doc.runs.get(run_id).ok_or_else(not_open)?;
        if let Some(previous) = attempts
            .iter()
            .find(|a| a.edits.iter().any(|e| e == digest))
        {
            return Ok(EditClaim::AlreadyApplied {
                attempt: previous.number,
            });
        }
        self.commit(|doc| {
            let open = doc
                .runs
                .get_mut(run_id)
                .and_then(|a| {
                    a.iter_mut()
                        .find(|a| a.number == attempt && a.state == AttemptState::Started)
                })
                .ok_or_else(not_open)?;
            open.edits.push(digest.to_string());
            Ok(EditClaim::Claimed)
        })
    }

    /// Finish an open attempt.
    pub fn finish(
        &mut self,
        run_id: &str,
        attempt: u32,
        outcome: AttemptOutcome,
    ) -> Result<(), JournalError> {
        self.close(run_id, attempt, AttemptState::Finished { outcome })
    }

    /// Give up on an open attempt (after an interruption), so another can
    /// start. Its edits stay recorded and are still refused.
    pub fn abandon(
        &mut self,
        run_id: &str,
        attempt: u32,
        reason: &str,
    ) -> Result<(), JournalError> {
        self.close(
            run_id,
            attempt,
            AttemptState::Abandoned {
                reason: reason.into(),
            },
        )
    }

    /// Forget a run.
    pub fn remove(&mut self, run_id: &str) -> Result<(), JournalError> {
        if !self.doc.runs.contains_key(run_id) {
            return Ok(());
        }
        self.commit(|doc| {
            doc.runs.remove(run_id);
            Ok(())
        })
    }

    fn close(
        &mut self,
        run_id: &str,
        attempt: u32,
        state: AttemptState,
    ) -> Result<(), JournalError> {
        self.commit(|doc| {
            let open = doc
                .runs
                .get_mut(run_id)
                .and_then(|a| {
                    a.iter_mut()
                        .find(|a| a.number == attempt && a.state == AttemptState::Started)
                })
                .ok_or_else(|| JournalError::NotOpen {
                    run_id: run_id.into(),
                    attempt,
                })?;
            open.state = state;
            Ok(())
        })
    }

    /// Apply `change` to a copy of the journal, write the copy, and only
    /// then adopt it, so a change that cannot be saved (a full disk, say)
    /// is not kept in memory either: memory never runs ahead of the disk.
    fn commit<T>(
        &mut self,
        change: impl FnOnce(&mut Document) -> Result<T, JournalError>,
    ) -> Result<T, JournalError> {
        let mut next = self.doc.clone();
        let value = change(&mut next)?;
        if let Some(path) = &self.path {
            write_atomically(path, &serde_json::to_vec_pretty(&next)?)?;
        }
        self.doc = next;
        Ok(value)
    }
}

/// A stable digest of an edit (a patch, or a path and its new content), to
/// claim it by.
pub fn edit_digest(edit: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(edit)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Write `bytes` to `path` by writing a sibling file and renaming it over,
/// so a crash leaves either the old document or the new one.
fn write_atomically(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        fs::create_dir_all(dir)?;
    }
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".{}.tmp", uuid::Uuid::new_v4().simple()));
    let tmp = PathBuf::from(tmp);
    {
        use std::io::Write;
        let mut file = fs::File::create(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
    }
    fs::rename(&tmp, path).inspect_err(|_| {
        let _ = fs::remove_file(&tmp);
    })
}
