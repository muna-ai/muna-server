/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use super::{Observation, Observer, Outcome};
use serde::Serialize;
use serde_json::Value;
use std::time::Duration;

#[derive(Default)]
pub struct OpenAIImagesObserver {
    output_count: Option<u64>,
}

#[derive(Serialize)]
pub struct ImageObservation {
    pub output_count: Option<u64>,
}

impl Observation for ImageObservation {
    fn kind(&self) -> &'static str {
        "images"
    }
}

impl Observer<Value> for OpenAIImagesObserver {
    type Observation = ImageObservation;

    fn observe(mut self, value: &Value, _: Duration) -> Self {
        self.output_count = value["data"]
            .as_array()
            .map(|images| images.len() as u64)
            .or(self.output_count);
        self
    }

    fn finish(self, _: Duration, _: Outcome) -> ImageObservation {
        ImageObservation {
            output_count: self.output_count,
        }
    }
}
