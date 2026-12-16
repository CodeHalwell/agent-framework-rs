//! The persisted store of feedback, and the scores drawn from it.

use std::collections::BTreeSet;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use agent_framework_router::{CandidateId, Score, ScoreSource, TaskKey};
use serde::{Deserialize, Serialize};

use crate::guidance::{ActiveGuidance, GuidanceEntry, GuidanceTarget};
use crate::signal::{Outcome, Rating, Verification};

/// What recording a signal did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Recorded {
    /// Kept.
    New,
    /// A signal with this id was already kept; nothing changed.
    Duplicate,
    /// The workspace has opted out; nothing was kept.
    OptedOut,
}

/// Which ratings count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum View {
    /// Verification results and real ratings.
    #[default]
    Real,
    /// As [`Real`](View::Real), plus simulated ratings. For trying a
    /// routing change out; never what production routing should use.
    WithSimulated,
}

/// How evidence becomes a score.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scoring {
    /// How much one rating counts against one verification result.
    pub rating_weight: f64,
    /// Where a score starts before evidence.
    pub prior: f64,
    /// How many signals' worth the prior counts for: it keeps one early
    /// result from deciding everything.
    pub prior_strength: f64,
}

impl Default for Scoring {
    fn default() -> Self {
        Self {
            rating_weight: 1.0,
            prior: 0.5,
            prior_strength: 1.0,
        }
    }
}

/// The evidence for one candidate on one task.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Summary {
    /// Verifications that passed.
    pub passed: u32,
    /// Verifications that failed.
    pub failed: u32,
    /// Runs that could not be verified. Never scored.
    pub unverified: u32,
    /// Ratings counted.
    pub ratings: u32,
    /// Their sum.
    pub rating_total: f64,
}

impl Summary {
    /// The score, or `None` with no scoreable evidence (unverified runs do
    /// not count).
    pub fn score(&self, scoring: &Scoring) -> Option<Score> {
        let verified = f64::from(self.passed + self.failed);
        let rated = f64::from(self.ratings) * scoring.rating_weight;
        // Ratings weighted to nothing are no evidence, and a prior alone is
        // not a score.
        let evidence = verified + rated;
        if evidence.is_nan() || evidence <= 0.0 {
            return None;
        }
        let counted = self.passed + self.failed + if rated > 0.0 { self.ratings } else { 0 };
        let value = (f64::from(self.passed)
            + self.rating_total * scoring.rating_weight
            + scoring.prior * scoring.prior_strength)
            / (evidence + scoring.prior_strength);
        let mut parts = Vec::new();
        if self.passed + self.failed > 0 {
            parts.push(format!(
                "{} of {} verified",
                self.passed,
                self.passed + self.failed
            ));
        }
        if self.ratings > 0 {
            parts.push(format!(
                "{} rating(s) averaging {:.2}",
                self.ratings,
                self.rating_total / f64::from(self.ratings)
            ));
        }
        if self.unverified > 0 {
            parts.push(format!("{} unverified left unscored", self.unverified));
        }
        Some(Score::new(value, counted, parts.join(", ")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ratings_weighted_to_nothing_give_no_score() {
        let rated_only = Summary {
            ratings: 3,
            rating_total: 2.4,
            ..Summary::default()
        };
        let ignoring_ratings = Scoring {
            rating_weight: 0.0,
            prior: 0.5,
            prior_strength: 0.0,
        };
        assert_eq!(rated_only.score(&ignoring_ratings), None);
        // With a prior to fall back on, still nothing: the prior is not
        // evidence.
        let with_prior = Scoring {
            prior_strength: 1.0,
            ..ignoring_ratings
        };
        assert_eq!(rated_only.score(&with_prior), None);
        // Verifications still count, and the ratings are not.
        let verified = Summary {
            passed: 1,
            ..rated_only
        };
        let score = verified.score(&ignoring_ratings).unwrap();
        assert_eq!(score.value, 1.0);
        assert_eq!(score.evidence, 1);
    }
}

/// Which signals [`LearningStore::reset`] removes. Unset fields match
/// anything.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResetScope {
    /// Only this workspace.
    pub workspace: Option<String>,
    /// Only this task class.
    pub task_class: Option<String>,
    /// Only this provider.
    pub provider: Option<String>,
    /// Only this model.
    pub model: Option<String>,
}

impl ResetScope {
    /// Everything.
    pub fn all() -> Self {
        Self::default()
    }

    /// One workspace.
    pub fn workspace(workspace: impl Into<String>) -> Self {
        Self {
            workspace: Some(workspace.into()),
            ..Self::default()
        }
    }

    /// Narrow to a task class.
    pub fn task_class(mut self, task_class: impl Into<String>) -> Self {
        self.task_class = Some(task_class.into());
        self
    }

    /// Narrow to a provider, and optionally its model.
    pub fn candidate(mut self, provider: impl Into<String>, model: Option<&str>) -> Self {
        self.provider = Some(provider.into());
        self.model = model.map(str::to_string);
        self
    }

    fn matches(&self, key: &crate::SignalKey) -> bool {
        self.workspace.as_ref().is_none_or(|w| *w == key.workspace)
            && self
                .task_class
                .as_ref()
                .is_none_or(|t| *t == key.task_class)
            && self.provider.as_ref().is_none_or(|p| *p == key.provider)
            && self.model.as_ref().is_none_or(|m| *m == key.model)
    }
}

/// Why the store refused.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum LearningError {
    /// Reading or writing the store failed.
    #[error("learning store i/o: {0}")]
    Io(#[from] io::Error),
    /// The store on disk could not be read.
    #[error("learning store is unreadable: {0}")]
    Corrupt(#[from] serde_json::Error),
    /// The store was written by a newer version of this crate.
    #[error("learning store version {0} is newer than this crate understands")]
    UnsupportedVersion(u32),
    /// No such guidance version.
    #[error("no guidance version {version} for {target:?}")]
    NoSuchGuidance {
        /// The target.
        target: GuidanceTarget,
        /// The version asked for.
        version: u32,
    },
}

const VERSION: u32 = 1;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Document {
    version: u32,
    #[serde(default)]
    verifications: Vec<Verification>,
    #[serde(default)]
    ratings: Vec<Rating>,
    #[serde(default)]
    simulated_ratings: Vec<Rating>,
    #[serde(default)]
    opted_out: BTreeSet<String>,
    #[serde(default)]
    guidance: Vec<GuidanceEntry>,
}

impl Document {
    fn empty() -> Self {
        Self {
            version: VERSION,
            ..Self::default()
        }
    }

    fn entry_mut(&mut self, target: &GuidanceTarget) -> Option<&mut GuidanceEntry> {
        self.guidance.iter_mut().find(|e| e.target == *target)
    }

    fn entry_or_new(&mut self, target: &GuidanceTarget) -> &mut GuidanceEntry {
        let index = match self.guidance.iter().position(|e| e.target == *target) {
            Some(index) => index,
            None => {
                self.guidance.push(GuidanceEntry::new(target.clone()));
                self.guidance.len() - 1
            }
        };
        &mut self.guidance[index]
    }
}

/// Verification results and ratings, kept apart, keyed by
/// [`SignalKey`](crate::SignalKey), deduplicated by signal id and written
/// through to a JSON file after every change.
///
/// Several handles, in one process or several, may share a store file.
/// Each change takes an exclusive lock on a sibling `<file>.lock`, reads the
/// store afresh, makes its checks (duplicate ids, opt-outs) against what it
/// read, writes and then releases the lock. So no handle overwrites
/// another's signals, opt-outs or guidance with an older copy. Between
/// changes, scores and the other reads answer from the copy this handle
/// read last; [`reload`](LearningStore::reload) brings it up to date. The
/// lock is advisory: it keeps store handles from interleaving, not other
/// programs that write the file. The lock file is left in place, since
/// removing it while another handle waits on it would let two handles in
/// at once.
#[derive(Debug)]
pub struct LearningStore {
    path: Option<PathBuf>,
    doc: Document,
    scoring: Scoring,
}

impl LearningStore {
    /// A store kept only in memory.
    pub fn in_memory() -> Self {
        Self {
            path: None,
            doc: Document::empty(),
            scoring: Scoring::default(),
        }
    }

    /// The store at `path`, created on first write.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, LearningError> {
        let path = path.as_ref().to_path_buf();
        let doc = read_document(&path)?;
        Ok(Self {
            path: Some(path),
            doc,
            scoring: Scoring::default(),
        })
    }

    /// Read the store again, to see what other handles have written since
    /// this one last read it. A store kept in memory has nothing to read.
    pub fn reload(&mut self) -> Result<(), LearningError> {
        if let Some(path) = &self.path {
            self.doc = read_document(path)?;
        }
        Ok(())
    }

    /// Use `scoring` to turn evidence into scores.
    pub fn with_scoring(mut self, scoring: Scoring) -> Self {
        self.scoring = scoring;
        self
    }

    /// The scoring in use.
    pub fn scoring(&self) -> &Scoring {
        &self.scoring
    }

    /// Record a verification result.
    pub fn record_verification(
        &mut self,
        verification: Verification,
    ) -> Result<Recorded, LearningError> {
        self.commit(|doc| {
            if doc.opted_out.contains(&verification.key.workspace) {
                return Ok(Recorded::OptedOut);
            }
            if doc
                .verifications
                .iter()
                .any(|v| v.signal_id == verification.signal_id)
            {
                return Ok(Recorded::Duplicate);
            }
            doc.verifications.push(verification);
            Ok(Recorded::New)
        })
    }

    /// Record a rating. Simulated ratings go to their own partition.
    pub fn record_rating(&mut self, rating: Rating) -> Result<Recorded, LearningError> {
        self.commit(|doc| {
            if doc.opted_out.contains(&rating.key.workspace) {
                return Ok(Recorded::OptedOut);
            }
            let partition = if rating.simulated {
                &mut doc.simulated_ratings
            } else {
                &mut doc.ratings
            };
            if partition.iter().any(|r| r.signal_id == rating.signal_id) {
                return Ok(Recorded::Duplicate);
            }
            partition.push(rating);
            Ok(Recorded::New)
        })
    }

    /// Every verification result kept.
    pub fn verifications(&self) -> &[Verification] {
        &self.doc.verifications
    }

    /// Every real rating kept.
    pub fn ratings(&self) -> &[Rating] {
        &self.doc.ratings
    }

    /// Every simulated rating kept.
    pub fn simulated_ratings(&self) -> &[Rating] {
        &self.doc.simulated_ratings
    }

    /// The evidence for `candidate` on `task`.
    pub fn summary(&self, task: &TaskKey, candidate: &CandidateId, view: View) -> Summary {
        let mut summary = Summary::default();
        if self.is_opted_out(&task.workspace) {
            return summary;
        }
        for v in &self.doc.verifications {
            if v.key.is_for(task, candidate) {
                match v.outcome {
                    Outcome::Passed => summary.passed += 1,
                    Outcome::Failed => summary.failed += 1,
                    Outcome::Unverified => summary.unverified += 1,
                }
            }
        }
        let simulated: &[Rating] = match view {
            View::Real => &[],
            View::WithSimulated => &self.doc.simulated_ratings,
        };
        for r in self.doc.ratings.iter().chain(simulated) {
            if r.key.is_for(task, candidate) {
                summary.ratings += 1;
                summary.rating_total += r.value;
            }
        }
        summary
    }

    /// The score for `candidate` on `task`, if there is evidence.
    pub fn score(&self, task: &TaskKey, candidate: &CandidateId, view: View) -> Option<Score> {
        self.summary(task, candidate, view).score(&self.scoring)
    }

    /// A [`ScoreSource`] over this store, for
    /// [`Router::route`](agent_framework_router::Router::route).
    pub fn scores(&self, view: View) -> Scores<'_> {
        Scores { store: self, view }
    }

    /// Stop recording and scoring signals for `workspace`. What is already
    /// kept stays until [`reset`](Self::reset).
    pub fn opt_out(&mut self, workspace: impl Into<String>) -> Result<(), LearningError> {
        let workspace = workspace.into();
        self.commit(|doc| {
            doc.opted_out.insert(workspace);
            Ok(())
        })
    }

    /// Resume recording and scoring for `workspace`.
    pub fn opt_in(&mut self, workspace: &str) -> Result<(), LearningError> {
        self.commit(|doc| {
            doc.opted_out.remove(workspace);
            Ok(())
        })
    }

    /// Whether `workspace` has opted out.
    pub fn is_opted_out(&self, workspace: &str) -> bool {
        self.doc.opted_out.contains(workspace)
    }

    /// Remove the real signals `scope` matches; returns how many went.
    pub fn reset(&mut self, scope: &ResetScope) -> Result<usize, LearningError> {
        self.commit(|doc| {
            let before = doc.verifications.len() + doc.ratings.len();
            doc.verifications.retain(|v| !scope.matches(&v.key));
            doc.ratings.retain(|r| !scope.matches(&r.key));
            Ok(before - doc.verifications.len() - doc.ratings.len())
        })
    }

    /// Remove the simulated ratings `scope` matches; returns how many went.
    pub fn reset_simulated(&mut self, scope: &ResetScope) -> Result<usize, LearningError> {
        self.commit(|doc| {
            let before = doc.simulated_ratings.len();
            doc.simulated_ratings.retain(|r| !scope.matches(&r.key));
            Ok(before - doc.simulated_ratings.len())
        })
    }

    /// Add a new, inactive version of `target`'s guidance; returns its
    /// number.
    pub fn propose_guidance(
        &mut self,
        target: GuidanceTarget,
        text: impl Into<String>,
        reason: impl Into<String>,
    ) -> Result<u32, LearningError> {
        let (text, reason) = (text.into(), reason.into());
        self.commit(|doc| Ok(doc.entry_or_new(&target).propose(text, reason)))
    }

    /// Make `version` of `target`'s guidance the active one.
    pub fn activate_guidance(
        &mut self,
        target: &GuidanceTarget,
        version: u32,
    ) -> Result<(), LearningError> {
        self.commit(|doc| {
            if doc.entry_mut(target).is_some_and(|e| e.activate(version)) {
                Ok(())
            } else {
                Err(LearningError::NoSuchGuidance {
                    target: target.clone(),
                    version,
                })
            }
        })
    }

    /// Withdraw the active version of `target`'s guidance and restore what
    /// was in force before that version was activated: the version active
    /// then, or none if guidance was off. Returns the version now active,
    /// or `None` when nothing was active to revert.
    pub fn revert_guidance(
        &mut self,
        target: &GuidanceTarget,
    ) -> Result<Option<Option<u32>>, LearningError> {
        self.commit(|doc| Ok(doc.entry_mut(target).and_then(GuidanceEntry::revert)))
    }

    /// Switch `target`'s guidance off, keeping its versions.
    pub fn disable_guidance(&mut self, target: &GuidanceTarget) -> Result<(), LearningError> {
        self.commit(|doc| {
            if let Some(entry) = doc.entry_mut(target) {
                entry.disable();
            }
            Ok(())
        })
    }

    /// Every target's guidance, for inspection.
    pub fn guidance(&self) -> &[GuidanceEntry] {
        &self.doc.guidance
    }

    /// The guidance to use for `provider`'s `model` on `task_class`: the
    /// task-class guidance when active, else the model-wide guidance.
    pub fn guidance_for(
        &self,
        provider: &str,
        model: &str,
        task_class: &str,
    ) -> Option<ActiveGuidance> {
        let specific = GuidanceTarget::model(provider, model).for_task_class(task_class);
        let general = GuidanceTarget::model(provider, model);
        [specific, general].into_iter().find_map(|target| {
            let entry = self.doc.guidance.iter().find(|e| e.target == target)?;
            let version = entry.active_version()?;
            Some(ActiveGuidance {
                target,
                version: version.version,
                text: version.text.clone(),
            })
        })
    }

    /// Apply `change` to a copy of the store, write the copy, and only then
    /// adopt it, so a change that cannot be saved (a full disk, say) is not
    /// kept in memory either and can simply be made again.
    ///
    /// On disk this happens under the store's lock, and starts from the
    /// store as it is on disk rather than this handle's copy, so `change`
    /// sees, and its checks take account of, what other handles have
    /// written. A change that alters nothing is not written.
    fn commit<T>(
        &mut self,
        change: impl FnOnce(&mut Document) -> Result<T, LearningError>,
    ) -> Result<T, LearningError> {
        let Some(path) = &self.path else {
            let mut next = self.doc.clone();
            let value = change(&mut next)?;
            self.doc = next;
            return Ok(value);
        };
        let mut lock = lock_file(path)?;
        let _held = lock.write()?;
        self.doc = read_document(path)?;
        let mut next = self.doc.clone();
        let value = change(&mut next)?;
        if next != self.doc {
            write_atomically(path, &serde_json::to_vec_pretty(&next)?)?;
            self.doc = next;
        }
        Ok(value)
    }
}

/// A [`ScoreSource`] over a [`LearningStore`]; see
/// [`LearningStore::scores`].
#[derive(Debug, Clone, Copy)]
pub struct Scores<'a> {
    store: &'a LearningStore,
    view: View,
}

impl ScoreSource for Scores<'_> {
    fn score(&self, task: &TaskKey, candidate: &CandidateId) -> Option<Score> {
        self.store.score(task, candidate, self.view)
    }
}

/// The store at `path`, or an empty one if there is none yet.
fn read_document(path: &Path) -> Result<Document, LearningError> {
    let doc: Document = match fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes)?,
        Err(e) if e.kind() == io::ErrorKind::NotFound => Document::empty(),
        Err(e) => return Err(e.into()),
    };
    if doc.version > VERSION {
        return Err(LearningError::UnsupportedVersion(doc.version));
    }
    Ok(doc)
}

/// The lock that changes to the store at `path` are made under: a sibling
/// file, since the store itself is replaced on every write.
fn lock_file(path: &Path) -> io::Result<fd_lock::RwLock<fs::File>> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        fs::create_dir_all(dir)?;
    }
    let mut lock = path.as_os_str().to_owned();
    lock.push(".lock");
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(lock)?;
    Ok(fd_lock::RwLock::new(file))
}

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
