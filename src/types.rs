// Copyright (C) 2026 Tim Molteno <tim@elec.ac.nz>
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Key names commonly used in Zarr group / array attributes.
pub mod attr_keys {
    /// Observing frequency in Hz.
    pub const FREQUENCY_HZ: &str = "frequency_hz";
    /// Total bandwidth in Hz.
    pub const BANDWIDTH_HZ: &str = "bandwidth_hz";
    /// Telescope name / identifier.
    pub const TELESCOPE: &str = "telescope";
    /// Integration (accumulation) time in seconds.
    pub const INTEGRATION_TIME_S: &str = "integration_time_s";
    /// Number of antennas.
    pub const NUM_ANTENNAS: &str = "num_antennas";
    /// Number of frequency channels (DSP / visibility data).
    pub const NUM_CHANNELS: &str = "num_channels";
    /// Per-channel bandwidth in Hz.
    pub const CHANNEL_WIDTH_HZ: &str = "channel_width_hz";
    /// Data format version.
    pub const VERSION: &str = "version";
    /// Data format type identifier.
    pub const DATA_TYPE: &str = "data_type";
    /// Observation timestamp (ISO-8601 / RFC 3339).
    pub const TIMESTAMP: &str = "timestamp";
}

/// Identifiers for the three TART data types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DataType {
    /// Raw voltage samples from the ADC.
    TartRawData,
    /// Channelised (DSP-processed) data.
    TartDspData,
    /// Correlated visibility data.
    Visibility,
}

impl DataType {
    /// Returns the string tag used in Zarr attributes.
    pub fn as_str(&self) -> &'static str {
        match self {
            DataType::TartRawData => "tart_raw_data",
            DataType::TartDspData => "tart_dsp_data",
            DataType::Visibility => "visibility",
        }
    }
}

/// Shared metadata attached to a TART Zarr group.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TartMetadata {
    /// Data type identifier.
    pub data_type: DataType,
    /// Version of the format.
    #[serde(default = "default_version")]
    pub version: String,
    /// Observation timestamp (ISO-8601 / RFC 3339).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<String>,
    /// Telescope name.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub telescope: Option<String>,
    /// Observing frequency (Hz).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_hz: Option<f64>,
    /// Bandwidth (Hz).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bandwidth_hz: Option<f64>,
    /// Integration time (seconds).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub integration_time_s: Option<f64>,
    /// Number of antennas.
    pub num_antennas: u32,
    /// Number of frequency channels (for DSP / visibility data).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_channels: Option<u32>,
    /// Channel width (Hz).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub channel_width_hz: Option<f64>,
    /// Any other custom attributes.
    #[serde(flatten)]
    pub extra: HashMap<String, serde_json::Value>,
}

fn default_version() -> String {
    "0.1.0".to_string()
}

impl TartMetadata {
    /// Create a new metadata struct for the given data type.
    pub fn new(data_type: DataType, num_antennas: u32) -> Self {
        Self {
            data_type,
            version: default_version(),
            timestamp: None,
            telescope: None,
            frequency_hz: None,
            bandwidth_hz: None,
            integration_time_s: None,
            num_antennas,
            num_channels: None,
            channel_width_hz: None,
            extra: HashMap::new(),
        }
    }

    /// Serialise metadata to a JSON map suitable for Zarr attributes.
    pub fn to_attributes(&self) -> HashMap<String, serde_json::Value> {
        let mut map = HashMap::new();
        map.insert(
            attr_keys::DATA_TYPE.to_string(),
            serde_json::Value::String(self.data_type.as_str().to_string()),
        );
        map.insert(
            attr_keys::VERSION.to_string(),
            serde_json::Value::String(self.version.clone()),
        );
        map.insert(
            attr_keys::NUM_ANTENNAS.to_string(),
            serde_json::Value::Number(serde_json::Number::from(self.num_antennas)),
        );

        if let Some(ref tel) = self.telescope {
            map.insert(
                attr_keys::TELESCOPE.to_string(),
                serde_json::Value::String(tel.clone()),
            );
        }
        if let Some(freq) = self.frequency_hz {
            map.insert(
                attr_keys::FREQUENCY_HZ.to_string(),
                serde_json::Value::Number(
                    serde_json::Number::from_f64(freq).unwrap_or(serde_json::Number::from(0)),
                ),
            );
        }
        if let Some(bw) = self.bandwidth_hz {
            map.insert(
                attr_keys::BANDWIDTH_HZ.to_string(),
                serde_json::Value::Number(
                    serde_json::Number::from_f64(bw).unwrap_or(serde_json::Number::from(0)),
                ),
            );
        }
        if let Some(it) = self.integration_time_s {
            map.insert(
                attr_keys::INTEGRATION_TIME_S.to_string(),
                serde_json::Value::Number(
                    serde_json::Number::from_f64(it).unwrap_or(serde_json::Number::from(0)),
                ),
            );
        }
        if let Some(nc) = self.num_channels {
            map.insert(
                attr_keys::NUM_CHANNELS.to_string(),
                serde_json::Value::Number(serde_json::Number::from(nc)),
            );
        }
        if let Some(cw) = self.channel_width_hz {
            map.insert(
                attr_keys::CHANNEL_WIDTH_HZ.to_string(),
                serde_json::Value::Number(
                    serde_json::Number::from_f64(cw).unwrap_or(serde_json::Number::from(0)),
                ),
            );
        }
        if let Some(ref ts) = self.timestamp {
            map.insert(
                attr_keys::TIMESTAMP.to_string(),
                serde_json::Value::String(ts.clone()),
            );
        }

        map.extend(self.extra.clone());
        map
    }

    /// Parse metadata from a Zarr attributes JSON map.
    pub fn from_attributes(attrs: &HashMap<String, serde_json::Value>) -> Result<Self, String> {
        let data_type_str = attrs
            .get(attr_keys::DATA_TYPE)
            .and_then(|v| v.as_str())
            .ok_or_else(|| "missing data_type attribute".to_string())?;

        let data_type = match data_type_str {
            "tart_raw_data" => DataType::TartRawData,
            "tart_dsp_data" => DataType::TartDspData,
            "visibility" => DataType::Visibility,
            other => return Err(format!("unknown data_type: {other}")),
        };

        let num_antennas = attrs
            .get(attr_keys::NUM_ANTENNAS)
            .and_then(|v| v.as_u64())
            .ok_or_else(|| "missing num_antennas attribute".to_string())? as u32;

        let mut meta = TartMetadata::new(data_type, num_antennas);

        meta.version = attrs
            .get(attr_keys::VERSION)
            .and_then(|v| v.as_str())
            .unwrap_or("0.1.0")
            .to_string();
        meta.telescope = attrs
            .get(attr_keys::TELESCOPE)
            .and_then(|v| v.as_str())
            .map(String::from);
        meta.frequency_hz = attrs
            .get(attr_keys::FREQUENCY_HZ)
            .and_then(|v| v.as_f64());
        meta.bandwidth_hz = attrs
            .get(attr_keys::BANDWIDTH_HZ)
            .and_then(|v| v.as_f64());
        meta.integration_time_s = attrs
            .get(attr_keys::INTEGRATION_TIME_S)
            .and_then(|v| v.as_f64());
        meta.num_channels = attrs.get(attr_keys::NUM_CHANNELS).and_then(|v| v.as_u64()).map(|v| v as u32);
        meta.channel_width_hz = attrs
            .get(attr_keys::CHANNEL_WIDTH_HZ)
            .and_then(|v| v.as_f64());
        meta.timestamp = attrs
            .get(attr_keys::TIMESTAMP)
            .and_then(|v| v.as_str())
            .map(String::from);
        meta.extra = attrs.clone();
        // Remove the keys we've already parsed so only "extra" keys remain.
        for key in &[
            attr_keys::DATA_TYPE,
            attr_keys::VERSION,
            attr_keys::TELESCOPE,
            attr_keys::FREQUENCY_HZ,
            attr_keys::BANDWIDTH_HZ,
            attr_keys::INTEGRATION_TIME_S,
            attr_keys::NUM_ANTENNAS,
            attr_keys::NUM_CHANNELS,
            attr_keys::CHANNEL_WIDTH_HZ,
            attr_keys::TIMESTAMP,
        ] {
            meta.extra.remove(*key);
        }

        Ok(meta)
    }
}

/// A complex number stored as separate real/imaginary values.
/// Used for ergonomic access to sample data without pulling in
/// a heavy numeric library dependency in the public API.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComplexF32 {
    pub re: f32,
    pub im: f32,
}

impl ComplexF32 {
    pub fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }
}

/// A complex number with double-precision components.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComplexF64 {
    pub re: f64,
    pub im: f64,
}

impl ComplexF64 {
    pub fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
}

impl From<ComplexF32> for ComplexF64 {
    fn from(c: ComplexF32) -> Self {
        ComplexF64 {
            re: c.re as f64,
            im: c.im as f64,
        }
    }
}
