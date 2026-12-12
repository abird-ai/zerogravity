//! Transport seam over the caller's existing scheduler; never owns shutdown.
use serde_json::Value;
pub use zerogravity_engine::embedding::{EmbeddingReceipt, EmbeddingRequest};
pub use zerogravity_engine::router::{
    Request, RequestEvents, SemanticRequest, ServiceError, ServingModel, ServingTextLimits,
    TextInput, pending::ServingCharge,
};
pub use zerogravity_engine::transcription::{
    TranscriptionLimits, TranscriptionReceipt, TranscriptionRequest,
};
use zerogravity_engine::{
    Runtime,
    router::{PrefixRequestScope, Router},
};

type Result<T> = std::result::Result<T, ServiceError>;

/// Short admission/snapshot operations only. Returned events retain their
/// original cancellation and physical owners; transport IO happens after return.
pub trait TextService: Send + Sync + 'static {
    fn request_admitted(
        &self,
        request: Request,
        ingress: Vec<ServingCharge>,
    ) -> Result<RequestEvents>;
    fn request_admitted_scoped(
        &self,
        request: Request,
        ingress: Vec<ServingCharge>,
        sharing: PrefixRequestScope,
    ) -> Result<RequestEvents> {
        let _ = (request, ingress, sharing);
        Err(ServiceError::new(
            400,
            "prefix_sharing_unsupported",
            "text service does not support scoped prefix sharing",
        ))
    }
    /// Protocol-neutral ingress. Legacy embedders retain their single-text
    /// API; a conversation requires an actual template-capable adapter.
    fn request_semantic_admitted(
        &self,
        request: SemanticRequest,
        ingress: Vec<ServingCharge>,
    ) -> Result<RequestEvents> {
        if request.input.is_chat() {
            self.validate_chat(&request.model)?;
        }
        self.request_admitted(request.into_legacy()?, ingress)
    }
    fn request_semantic_admitted_scoped(
        &self,
        request: SemanticRequest,
        ingress: Vec<ServingCharge>,
        sharing: PrefixRequestScope,
    ) -> Result<RequestEvents> {
        if request.input.is_chat() {
            self.validate_chat(&request.model)?;
        }
        self.request_admitted_scoped(request.into_legacy()?, ingress, sharing)
    }
    /// Borrow the admitted text intent. Legacy embedders explicitly refuse
    /// rather than estimate counts or open a generation receipt.
    fn count_input_tokens(&self, _model: &str, _input: &TextInput) -> Result<usize> {
        Err(ServiceError::new(
            400,
            "unsupported_capability",
            "text service does not support input token counting",
        ))
    }
    /// Only actual qualified adapters opt into this wire route. Legacy
    /// services remain unsupported, without an extra scheduler or model map.
    fn embedding_dimensions(&self, _alias: &str) -> Result<usize> {
        Err(ServiceError::new(
            404,
            "not_found",
            "embedding endpoint unavailable",
        ))
    }
    fn request_embeddings_admitted(
        &self,
        _request: EmbeddingRequest,
        _dimensions: usize,
        _ingress: Vec<ServingCharge>,
    ) -> Result<EmbeddingReceipt> {
        Err(ServiceError::new(
            404,
            "not_found",
            "embedding endpoint unavailable",
        ))
    }
    fn transcription_limits(&self, _alias: &str) -> Result<TranscriptionLimits> {
        Err(ServiceError::new(
            404,
            "not_found",
            "transcription endpoint unavailable",
        ))
    }
    fn request_transcription_admitted(
        &self,
        _request: TranscriptionRequest,
        _limits: TranscriptionLimits,
        _ingress: Vec<ServingCharge>,
    ) -> Result<TranscriptionReceipt> {
        Err(ServiceError::new(
            404,
            "not_found",
            "transcription endpoint unavailable",
        ))
    }
    fn translation_limits(&self, _alias: &str) -> Result<TranscriptionLimits> {
        Err(ServiceError::new(
            404,
            "not_found",
            "translation endpoint unavailable",
        ))
    }
    fn request_translation_admitted(
        &self,
        _request: TranscriptionRequest,
        _limits: TranscriptionLimits,
        _ingress: Vec<ServingCharge>,
    ) -> Result<TranscriptionReceipt> {
        Err(ServiceError::new(
            404,
            "not_found",
            "translation endpoint unavailable",
        ))
    }
    fn realtime_text_registration(&self, _alias: &str) -> Result<u64> {
        Err(ServiceError::new(
            404,
            "not_found",
            "realtime text unavailable",
        ))
    }
    fn request_realtime_text_admitted(
        &self,
        _request: SemanticRequest,
        _registration: u64,
        _ingress: Vec<ServingCharge>,
        _sharing: Option<PrefixRequestScope>,
    ) -> Result<RequestEvents> {
        Err(ServiceError::new(
            404,
            "not_found",
            "realtime text unavailable",
        ))
    }
    fn charge_ingress(&self, session: &str, bytes: u64) -> Result<ServingCharge>;
    fn model_ids(&self) -> Result<Vec<String>>;
    /// Legacy transports with IDs alone make no claims about the backing source or capacities.
    fn model_directory(&self) -> Result<Vec<ServingModel>> {
        Ok(self
            .model_ids()?
            .into_iter()
            .map(|id| ServingModel {
                id,
                name: None,
                text: None,
            })
            .collect())
    }
    fn max_output(&self) -> Result<usize>;
    fn admission(&self) -> Result<Value>;
    /// Capability check for legacy embedding adapters.
    fn validate_chat(&self, _model: &str) -> Result<()> {
        Ok(())
    }
    /// Cold validation; an unconfigured runtime may still be configured later.
    fn require_open(&self) -> crate::Result<()> {
        Ok(())
    }
}

impl TextService for Runtime {
    fn realtime_text_registration(&self, alias: &str) -> Result<u64> {
        Runtime::realtime_text_registration(self, alias)
    }
    fn request_realtime_text_admitted(
        &self,
        request: SemanticRequest,
        registration: u64,
        ingress: Vec<ServingCharge>,
        sharing: Option<PrefixRequestScope>,
    ) -> Result<RequestEvents> {
        Runtime::request_realtime_text_admitted(self, request, registration, ingress, sharing)
    }
    fn translation_limits(&self, alias: &str) -> Result<TranscriptionLimits> {
        self.public_translation_limits(alias)
    }
    fn request_translation_admitted(
        &self,
        request: TranscriptionRequest,
        limits: TranscriptionLimits,
        ingress: Vec<ServingCharge>,
    ) -> Result<TranscriptionReceipt> {
        let receipt = self.request_public_translation(request, limits);
        drop(ingress);
        receipt
    }
    fn transcription_limits(&self, alias: &str) -> Result<TranscriptionLimits> {
        self.public_transcription_limits(alias)
    }
    fn request_transcription_admitted(
        &self,
        request: TranscriptionRequest,
        limits: TranscriptionLimits,
        ingress: Vec<ServingCharge>,
    ) -> Result<TranscriptionReceipt> {
        let receipt = self.request_public_transcription(request, limits);
        drop(ingress);
        receipt
    }
    fn embedding_dimensions(&self, alias: &str) -> Result<usize> {
        self.public_embedding_dimensions(alias)
    }
    fn request_embeddings_admitted(
        &self,
        request: EmbeddingRequest,
        dimensions: usize,
        ingress: Vec<ServingCharge>,
    ) -> Result<EmbeddingReceipt> {
        // Native admission prices the actual owned input capacities. Keep
        // the ingress owner through that handoff, then retire the JSON/copy
        // allowance. No transport-owned inference work.
        let receipt = self.request_public_embeddings(request, dimensions);
        drop(ingress);
        receipt
    }
    fn count_input_tokens(&self, model: &str, input: &TextInput) -> Result<usize> {
        Runtime::count_input_tokens(self, model, input)
    }

    fn validate_chat(&self, model: &str) -> Result<()> {
        self.with_text_router(|router| router.validate_chat(model))
    }
    fn request_admitted(
        &self,
        request: Request,
        ingress: Vec<ServingCharge>,
    ) -> Result<RequestEvents> {
        self.request_semantic_admitted(request.into(), ingress)
    }
    fn request_admitted_scoped(
        &self,
        request: Request,
        ingress: Vec<ServingCharge>,
        sharing: PrefixRequestScope,
    ) -> Result<RequestEvents> {
        self.request_semantic_admitted_scoped(request.into(), ingress, sharing)
    }
    fn request_semantic_admitted(
        &self,
        request: SemanticRequest,
        ingress: Vec<ServingCharge>,
    ) -> Result<RequestEvents> {
        self.request_semantic_ingress(request, ingress, None)
    }
    fn request_semantic_admitted_scoped(
        &self,
        request: SemanticRequest,
        ingress: Vec<ServingCharge>,
        sharing: PrefixRequestScope,
    ) -> Result<RequestEvents> {
        self.request_semantic_ingress(request, ingress, Some(sharing))
    }
    fn charge_ingress(&self, session: &str, bytes: u64) -> Result<ServingCharge> {
        self.with_text_router(|router| router.charge_ingress(session, bytes))
    }
    fn model_ids(&self) -> Result<Vec<String>> {
        self.with_text_router(TextService::model_ids)
    }
    fn model_directory(&self) -> Result<Vec<ServingModel>> {
        self.with_text_router(TextService::model_directory)
    }
    fn max_output(&self) -> Result<usize> {
        self.with_text_router(TextService::max_output)
    }
    fn admission(&self) -> Result<Value> {
        self.with_text_router(TextService::admission)
    }
    fn require_open(&self) -> crate::Result<()> {
        Runtime::require_open(self)
    }
}

impl TextService for Router {
    fn realtime_text_registration(&self, alias: &str) -> Result<u64> {
        Router::realtime_text_registration(self, alias)
    }
    fn request_realtime_text_admitted(
        &self,
        request: SemanticRequest,
        registration: u64,
        ingress: Vec<ServingCharge>,
        sharing: Option<PrefixRequestScope>,
    ) -> Result<RequestEvents> {
        Router::request_realtime_text_admitted(self, request, registration, ingress, sharing)
    }
    fn translation_limits(&self, alias: &str) -> Result<TranscriptionLimits> {
        self.public_translation_limits(alias)
    }
    fn request_translation_admitted(
        &self,
        request: TranscriptionRequest,
        limits: TranscriptionLimits,
        ingress: Vec<ServingCharge>,
    ) -> Result<TranscriptionReceipt> {
        let receipt = self.request_public_translation(request, limits);
        drop(ingress);
        receipt
    }
    fn transcription_limits(&self, alias: &str) -> Result<TranscriptionLimits> {
        self.public_transcription_limits(alias)
    }
    fn request_transcription_admitted(
        &self,
        request: TranscriptionRequest,
        limits: TranscriptionLimits,
        ingress: Vec<ServingCharge>,
    ) -> Result<TranscriptionReceipt> {
        let receipt = self.request_public_transcription(request, limits);
        drop(ingress);
        receipt
    }
    fn embedding_dimensions(&self, alias: &str) -> Result<usize> {
        self.public_embedding_dimensions(alias)
    }
    fn request_embeddings_admitted(
        &self,
        request: EmbeddingRequest,
        dimensions: usize,
        ingress: Vec<ServingCharge>,
    ) -> Result<EmbeddingReceipt> {
        let receipt = self.request_public_embeddings(request, dimensions);
        drop(ingress);
        receipt
    }
    fn count_input_tokens(&self, model: &str, input: &TextInput) -> Result<usize> {
        Router::count_input_tokens(self, model, input)
    }

    fn validate_chat(&self, model: &str) -> Result<()> {
        Router::validate_chat(self, model)
    }
    fn request_admitted(
        &self,
        request: Request,
        ingress: Vec<ServingCharge>,
    ) -> Result<RequestEvents> {
        Router::request_admitted(self, request, ingress)
    }
    fn request_admitted_scoped(
        &self,
        request: Request,
        ingress: Vec<ServingCharge>,
        sharing: PrefixRequestScope,
    ) -> Result<RequestEvents> {
        Router::request_semantic_ingress(self, request.into(), ingress, Some(sharing))
    }
    fn request_semantic_admitted(
        &self,
        request: SemanticRequest,
        ingress: Vec<ServingCharge>,
    ) -> Result<RequestEvents> {
        Router::request_semantic_admitted(self, request, ingress)
    }
    fn request_semantic_admitted_scoped(
        &self,
        request: SemanticRequest,
        ingress: Vec<ServingCharge>,
        sharing: PrefixRequestScope,
    ) -> Result<RequestEvents> {
        Router::request_semantic_ingress(self, request, ingress, Some(sharing))
    }
    fn charge_ingress(&self, session: &str, bytes: u64) -> Result<ServingCharge> {
        Router::charge_ingress(self, session, bytes)
    }
    fn model_ids(&self) -> Result<Vec<String>> {
        Ok(Router::serving_model_ids(self).collect())
    }
    fn model_directory(&self) -> Result<Vec<ServingModel>> {
        Ok(self.serving_models(None))
    }
    fn max_output(&self) -> Result<usize> {
        Ok(Router::max_output(self))
    }
    fn admission(&self) -> Result<Value> {
        Router::admission(self)
    }
}
