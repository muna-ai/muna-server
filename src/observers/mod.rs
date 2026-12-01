/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

//! Pure model/protocol observers copied from control-plane/src/observers.
//! Keep the folds identical until they can move into muna-rs. Node-local
//! collection and scheduling measurements live in serving::performance.
#![allow(dead_code, unused_imports)]

mod _generation;
mod _observer;
mod completions;
mod embeddings;
mod images;
mod messages;
mod transcriptions;

pub use _generation::GenerationObservation;
pub use _observer::{Observation, Observer, Outcome};
pub use completions::OpenAICompletionObserver;
pub use embeddings::{EmbeddingObservation, OpenAIEmbeddingsObserver};
pub use images::{ImageObservation, OpenAIImagesObserver};
pub use messages::AnthropicMessagesObserver;
pub use transcriptions::{OpenAITranscriptionsObserver, TranscriptionObservation};

#[cfg(test)]
mod tests;
