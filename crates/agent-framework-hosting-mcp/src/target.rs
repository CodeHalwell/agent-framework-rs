//! The agent or workflow an MCP tool runs: an instance or a factory.
//!
//! The Rust counterpart of upstream's `AgentState` / `WorkflowState` target
//! handling (`agent_framework_hosting._state`), without the session store,
//! which the agent tool holds itself.

use std::fmt;
use std::future::Future;
use std::sync::Arc;

use agent_framework_core::error::Result;
use futures::future::BoxFuture;
use tokio::sync::OnceCell;

type Factory<T> = Arc<dyn Fn() -> BoxFuture<'static, Result<Arc<T>>> + Send + Sync>;

/// The target of an MCP tool adapter: one shared instance, or a factory
/// called to produce one.
///
/// A factory's result is cached after its first success by default
/// ([`cache`](Self::cache)), as upstream's `cache_target=True`. Turn caching
/// off when each call needs an independent instance — notably for a
/// [`Workflow`](agent_framework_core::workflow::Workflow) whose executors
/// keep per-run state, or one that does not support concurrent runs.
pub struct McpTarget<T: ?Sized + Send + Sync + 'static> {
    inner: Inner<T>,
}

enum Inner<T: ?Sized + Send + Sync + 'static> {
    Instance(Arc<T>),
    Factory {
        factory: Factory<T>,
        cache: bool,
        cell: OnceCell<Arc<T>>,
    },
}

impl<T: ?Sized + Send + Sync + 'static> McpTarget<T> {
    /// A target that always resolves to `target`.
    pub fn instance(target: Arc<T>) -> Self {
        Self {
            inner: Inner::Instance(target),
        }
    }

    /// A target produced by `factory` (cached after the first success; see
    /// [`cache`](Self::cache)). A synchronous factory returns a ready
    /// future (`async move { ... }`).
    pub fn factory<F, Fut>(factory: F) -> Self
    where
        F: Fn() -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Arc<T>>> + Send + 'static,
    {
        Self {
            inner: Inner::Factory {
                factory: Arc::new(move || Box::pin(factory())),
                cache: true,
                cell: OnceCell::new(),
            },
        }
    }

    /// Whether a factory's result is cached and reused (default `true`).
    /// No effect on an instance target.
    #[must_use]
    pub fn cache(mut self, cache: bool) -> Self {
        if let Inner::Factory { cache: c, .. } = &mut self.inner {
            *c = cache;
        }
        self
    }

    /// Whether this target is a single instance (resolution cannot fail).
    pub fn is_instance(&self) -> bool {
        matches!(self.inner, Inner::Instance(_))
    }

    /// Resolve the target: the instance, the cached factory result, or a new
    /// factory result. A failed factory call is not cached.
    pub async fn get(&self) -> Result<Arc<T>> {
        match &self.inner {
            Inner::Instance(target) => Ok(target.clone()),
            Inner::Factory {
                factory,
                cache: true,
                cell,
            } => cell.get_or_try_init(|| factory()).await.cloned(),
            Inner::Factory { factory, .. } => factory().await,
        }
    }
}

impl<T: ?Sized + Send + Sync + 'static> From<Arc<T>> for McpTarget<T> {
    fn from(target: Arc<T>) -> Self {
        Self::instance(target)
    }
}

impl<T: ?Sized + Send + Sync + 'static> fmt::Debug for McpTarget<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.inner {
            Inner::Instance(_) => f.write_str("McpTarget::Instance"),
            Inner::Factory { cache, .. } => f
                .debug_struct("McpTarget::Factory")
                .field("cache", cache)
                .finish(),
        }
    }
}
