//! Reusable interchange plan -> SoundCraft session. No processes, UI, or filesystem access.
//! Readers supply rational seconds. Endpoints are rounded independently (nearest, ties away
//! from zero), so adjacent edits share exactly the same boundary without cumulative drift.
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]
pub mod aaf;
pub mod ptx;
mod ptx_kit;

use serde::{Deserialize, Serialize};
use soundcraft_model::{ChannelFormat, Clip, ClipId, MarkerId, MarkerKind, MemoryLocation, Session, Source, SourceId, Track, TrackId, TrackKind};
use soundcraft_time::{FrameRate, MAX_POSITION, SampleRate, TempoMap};
use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Debug, thiserror::Error)]
#[error("interchange: {0}")]
pub struct ImportError(pub String);
type Result<T> = std::result::Result<T, ImportError>;
fn invalid(s: &str) -> ImportError {
    ImportError(s.into())
}

/// Rational seconds [numerator, denominator]. Both must be nonnegative, denominator > 0.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Rational(pub i64, pub i64);
impl Rational {
    pub fn samples(self, hz: u32) -> Result<i64> {
        if self.0 < 0 || self.1 <= 0 {
            return Err(invalid("negative time or invalid denominator"));
        }
        let n = i128::from(self.0) * i128::from(hz);
        let d = i128::from(self.1);
        let v = (n + d / 2) / d;
        if v > i128::from(MAX_POSITION) {
            return Err(invalid("time exceeds SoundCraft limit"));
        }
        i64::try_from(v).map_err(|_| invalid("time overflow"))
    }
}
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub schema_version: u32,
    pub name: String,
    pub sample_rate: u32,
    pub timecode_start: Rational,
    pub frame_rate: Option<TimecodeRate>,
    pub sources: Vec<Media>,
    pub tracks: Vec<ImportTrack>,
    pub warnings: Vec<String>,
    /// Some source DAWs stack clips on one track and sum the overlap in playback. When set, the
    /// builder keeps that overlap (clips still need positive length and a source window); the
    /// default stays the strict edit-list contract every other reader upholds.
    #[serde(default)]
    pub allow_overlapping_clips: bool,
    /// Tempo changes at tick positions (960 ticks per quarter note), applied in tick order.
    #[serde(default)]
    pub tempo_changes: Vec<TempoChange>,
    /// Meter (time signature) changes at tick positions.
    #[serde(default)]
    pub meter_changes: Vec<MeterChange>,
    /// Memory locations (markers and stored selections) of the source session.
    #[serde(default)]
    pub markers: Vec<ImportMarker>,
    /// Key signatures at tick positions; the builder converts ticks with the tempo map above.
    #[serde(default)]
    pub key_signatures: Vec<ImportKey>,
}
/// One tempo change of a source session: a bpm at a tick position.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TempoChange {
    pub tick: u64,
    pub bpm: f64,
}
/// One meter (time signature) change of a source session.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeterChange {
    pub tick: u64,
    pub numerator: u32,
    pub denominator: u32,
}
/// One memory location (marker or stored selection) of a source session.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImportMarker {
    /// The user-visible number the source session recorded.
    pub number: u32,
    pub name: String,
    /// How the source session classified it: "marker", "selection" or "none"; anything else lands
    /// as a plain marker.
    pub kind: String,
    /// The unit `start` and `end` are stored in: "ticks" or "samples".
    pub unit: String,
    pub start: u64,
    pub end: u64,
    /// The comment the source session recorded, when it recorded one.
    #[serde(default)]
    pub comments: String,
}
/// One key signature of a source session, at a tick position.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImportKey {
    pub tick: u64,
    pub key: String,
}
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TimecodeRate {
    pub rate: Rational,
    pub drop: bool,
}
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Media {
    pub key: String,
    pub name: String,
    pub path: String,
    pub channels: u16,
    pub frames: u64,
    pub sample_rate: u32,
}
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImportTrack {
    pub name: String,
    pub channels: u16,
    pub clips: Vec<ImportClip>,
    /// The insert-slot plugins the source session stored on this track, in slot order.
    #[serde(default)]
    pub inserts: Vec<ImportInsert>,
}
/// One insert-slot plugin of a source session. It rides into the session as a bypassed
/// representation: `plugin` keeps the name the source session recorded (the session UI shows it
/// dimmed while no matching plugin is installed), and the decoded numeric parameters stay on the
/// insert for a future conversion. Another product's plugin audio state cannot be recreated
/// here, so an imported insert never runs on its own.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImportInsert {
    /// Slot index (0 = A). A slot beyond the session's insert capacity is reported, not placed.
    pub slot: u16,
    /// The plugin name the source session recorded for this slot.
    pub plugin: String,
    /// The manufacturer code the source session recorded, when it recorded one.
    #[serde(default)]
    pub vendor: String,
    /// The preset/state name the source session recorded, when it recorded one.
    #[serde(default)]
    pub preset: String,
    /// How the source session's plugin table classified the plugin ("effect", "instrument"),
    /// when it classified it.
    #[serde(default)]
    pub kind: String,
    /// The stored active bit, preserved for the report; the imported insert is always bypassed.
    #[serde(default)]
    pub stored_active: Option<bool>,
    /// The stored bypass bit, preserved for the report; the imported insert is always bypassed.
    #[serde(default)]
    pub stored_bypass: Option<bool>,
    /// The decoded numeric parameters, preserved for a future conversion; never applied here.
    #[serde(default)]
    pub params: BTreeMap<String, f32>,
}
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImportClip {
    pub name: String,
    pub source: String,
    pub start: Rational,
    pub end: Rational,
    pub offset: Rational,
}
#[derive(Debug, Serialize)]
pub struct HandleReport {
    pub clip: String,
    pub before: i64,
    pub after: i64,
}
#[derive(Debug, Serialize)]
pub struct Report {
    pub warnings: Vec<String>,
    pub handles: Vec<HandleReport>,
}
pub struct Imported {
    pub session: Session,
    pub report: Report,
}

fn layout(channels: u16) -> Result<ChannelFormat> {
    match channels {
        1 => Ok(ChannelFormat::Mono),
        2 => Ok(ChannelFormat::Stereo),
        _ => Err(invalid("only mono/stereo supported")),
    }
}
fn name(s: &str) -> Result<()> {
    if s.chars().count() > soundcraft_model::MAX_NAME_CHARS || s.is_empty() {
        return Err(invalid("name empty or too long for SoundCraft"));
    }
    Ok(())
}
fn frame_rate(tc: &TimecodeRate) -> Result<FrameRate> {
    let Rational(n, d) = tc.rate;
    if n <= 0 || d <= 0 {
        return Err(invalid("invalid frame rate"));
    }
    FrameRate::ALL
        .into_iter()
        .find(|r| {
            let (rn, rd) = r.rational();
            i128::from(n) * i128::from(rd) == i128::from(rn) * i128::from(d) && r.is_drop() == tc.drop
        })
        .ok_or_else(|| invalid("unsupported frame rate/drop combination"))
}
/// Build transactionally. On any error no partial session is returned. The caller must verify
/// media bytes against the metadata before using the plan; see the CLI for a bounded probe.
pub fn build_session(plan: Plan) -> Result<Imported> {
    if plan.schema_version != 1 {
        return Err(invalid("unsupported interchange schema"));
    }
    if plan.sources.len() > 100_000 || plan.tracks.len() > 100_000 || plan.tracks.iter().map(|t| t.clips.len()).sum::<usize>() > 100_000 {
        return Err(invalid("too many sources/tracks/clips"));
    }
    if plan.tempo_changes.len() + plan.meter_changes.len() + plan.markers.len() + plan.key_signatures.len() > 100_000 {
        return Err(invalid("too many timeline records"));
    }
    name(&plan.name)?;
    let sr = SampleRate::new(plan.sample_rate).map_err(|e| ImportError(e.to_string()))?;
    let mut s = Session::new(&plan.name, sr);
    s.timecode_start = plan.timecode_start.samples(sr.hz())?;
    if let Some(tc) = &plan.frame_rate {
        s.frame_rate = frame_rate(tc)?;
    }
    let mut timeline_warns: Vec<String> = Vec::new();
    for ev in &plan.tempo_changes {
        let tick = i64::try_from(ev.tick).unwrap_or(i64::MAX);
        if let Err(e) = s.tempo.set_tempo(tick, ev.bpm) {
            timeline_warns.push(format!("the tempo change at tick {} was not applied: {e}", ev.tick));
        }
    }
    for ev in &plan.meter_changes {
        let tick = i64::try_from(ev.tick).unwrap_or(i64::MAX);
        if let Err(e) = s.tempo.set_meter(tick, ev.numerator, ev.denominator) {
            timeline_warns.push(format!("the meter change at tick {} was not applied: {e}", ev.tick));
        }
    }
    fn tick_samples(map: &TempoMap, sr: SampleRate, tick: u64) -> i64 {
        map.tick_to_samples(i64::try_from(tick).unwrap_or(i64::MAX), sr)
    }
    let mut seen_numbers: HashSet<u32> = HashSet::new();
    let mut placed_markers: Vec<MemoryLocation> = Vec::new();
    for m in &plan.markers {
        if !seen_numbers.insert(m.number) {
            timeline_warns.push(format!("marker {} \"{}\" repeats a marker number and was not imported", m.number, m.name));
            continue;
        }
        // Sample values are capped at MAX_POSITION, so the cast back to i64 cannot overflow.
        let pos = |v: u64| if m.unit == "ticks" { tick_samples(&s.tempo, sr, v) } else { v.min(MAX_POSITION as u64) as i64 };
        placed_markers.push(MemoryLocation {
            id: MarkerId(0),
            number: m.number,
            name: m.name.clone(),
            kind: match m.kind.as_str() {
                "selection" => MarkerKind::Selection,
                "none" => MarkerKind::None,
                _ => MarkerKind::Marker,
            },
            start: pos(m.start),
            end: pos(m.end),
            comments: m.comments.clone(),
            color: None,
            ruler: 1,
            track: None,
        });
    }
    let mut placed_keys: Vec<(i64, String)> = Vec::new();
    for k in &plan.key_signatures {
        placed_keys.push((tick_samples(&s.tempo, sr, k.tick), k.key.clone()));
    }
    for mut m in placed_markers {
        m.id = MarkerId(s.alloc());
        s.markers.push(m);
    }
    s.key_signatures.extend(placed_keys);
    let mut ids = HashMap::new();
    for m in &plan.sources {
        name(&m.name)?;
        layout(m.channels)?;
        if m.sample_rate != sr.hz() || m.frames == 0 || m.frames > MAX_POSITION as u64 || m.path.is_empty() {
            return Err(invalid("invalid media metadata or mixed sample rates (resampling unsupported)"));
        }
        let id = SourceId(s.alloc());
        if ids.insert(m.key.as_str(), (id, m.frames, m.channels)).is_some() {
            return Err(invalid("duplicate source key"));
        }
        s.sources.push(Source {
            id,
            name: m.name.clone(),
            path: m.path.clone(),
            channels: m.channels,
            frames: m.frames,
            sample_rate: m.sample_rate,
            format: soundcraft_model::FileFormat::Wav,
            media_identity: None,
            original_media_identity: None,
            reference: Default::default(),
            time_reference: 0,
            unsaved: false,
        });
    }
    let mut report = Report { warnings: plan.warnings.clone(), handles: Vec::new() };
    report.warnings.extend(timeline_warns);
    for t in &plan.tracks {
        name(&t.name)?;
        let track_id = TrackId(s.alloc());
        // Construct directly: add_track intentionally renames duplicates, interchange must not.
        let mut track = Track::new(track_id, &t.name, TrackKind::Audio, layout(t.channels)?, s.next_track_color());
        for ins in &t.inserts {
            let slot = usize::from(ins.slot);
            if slot >= soundcraft_model::INSERT_SLOTS {
                report.warnings.push(format!(
                    "insert \"{}\" on {} sits in slot {} beyond the session's {} insert slots; the name is reported, not placed",
                    ins.plugin,
                    t.name,
                    ins.slot,
                    soundcraft_model::INSERT_SLOTS
                ));
                continue;
            }
            if track.mixer.inserts[slot].is_some() {
                report.warnings.push(format!("two inserts claim slot {} of {}; the first kept, the second reported only", ins.slot, t.name));
                continue;
            }
            let mut model = soundcraft_model::Insert::new(ins.plugin.clone());
            model.params = ins.params.clone();
            if !ins.preset.is_empty() {
                model.preset = ins.preset.clone();
            }
            // The source plugin's audio state cannot be converted here, so the representation
            // never runs: bypassed and inactive until someone replaces it with a real plugin.
            model.bypass = true;
            model.active = false;
            track.mixer.inserts[slot] = Some(model);
        }
        let mut previous_end = 0;
        for c in &t.clips {
            name(&c.name)?;
            let (source, frames, channels) = ids.get(c.source.as_str()).ok_or_else(|| invalid("unknown source key"))?;
            if *channels != t.channels {
                return Err(invalid("clip/track layout mismatch"));
            }
            let start = c.start.samples(sr.hz())?;
            let end = c.end.samples(sr.hz())?;
            let offset = c.offset.samples(sr.hz())?;
            if end <= start || (!plan.allow_overlapping_clips && start < previous_end) {
                return Err(invalid("zero/negative duration or overlapping/out-of-order clips"));
            }
            let length = end - start;
            let source_end = offset.checked_add(length).ok_or_else(|| invalid("source window overflow"))?;
            if source_end > *frames as i64 {
                return Err(invalid("clip extends beyond source; refusing truncated handles"));
            }
            let clip = Clip::audio(ClipId(s.alloc()), &c.name, *source, offset, start, length);
            track.playlist_mut().ok_or_else(|| invalid("missing playlist"))?.clips.push(clip);
            report.handles.push(HandleReport { clip: c.name.clone(), before: offset, after: *frames as i64 - source_end });
            previous_end = end;
        }
        s.tracks.push(track);
    }
    s.comments = "Imported by soundcraft-interchange schema v1; see accompanying import report for limitations.".into();
    Ok(Imported { session: s, report })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    fn plan() -> Plan {
        Plan {
            schema_version: 1,
            name: "Test".into(),
            sample_rate: 48000,
            timecode_start: Rational(3600, 1),
            frame_rate: Some(TimecodeRate { rate: Rational(25, 1), drop: false }),
            warnings: vec![],
            allow_overlapping_clips: false,
            tempo_changes: Vec::new(),
            meter_changes: Vec::new(),
            markers: Vec::new(),
            key_signatures: Vec::new(),
            sources: vec![Media { key: "s".into(), name: "src".into(), path: "a.wav".into(), channels: 1, frames: 480000, sample_rate: 48000 }],
            tracks: vec![ImportTrack {
                name: "DX".into(),
                channels: 1,
                clips: vec![ImportClip {
                    name: "cut".into(),
                    source: "s".into(),
                    start: Rational(1, 1),
                    end: Rational(3, 1),
                    offset: Rational(2, 1),
                }],
                inserts: Vec::new(),
            }],
        }
    }
    #[test]
    fn positions_offsets_handles_and_roundtrip() {
        let result = build_session(plan()).unwrap();
        let c = &result.session.tracks[0].clips()[0];
        assert_eq!((c.start, c.length, c.source_offset()), (48000, 96000, 96000));
        assert_eq!((result.report.handles[0].before, result.report.handles[0].after), (96000, 288000));
        assert_eq!(result.session.timecode_start, 172800000);
        let back = Session::from_json(&result.session.to_json().unwrap()).unwrap();
        assert_eq!(back.tracks[0].clips()[0], *c);
    }
    #[test]
    fn adjacent_fractional_frame_boundaries_never_drift() {
        for n in 1..10000 {
            let a = Rational(n * 1001, 24000).samples(48000).unwrap();
            let b = Rational((n + 1) * 1001, 24000).samples(48000).unwrap();
            assert_eq!(b - a, 2002);
        }
        assert_eq!(Rational(1, 96000).samples(48000).unwrap(), 1);
    }
    #[test]
    fn fractional_sample_boundaries_use_absolute_endpoints() {
        let mut p = plan();
        p.sample_rate = 44100;
        p.sources[0].sample_rate = 44100;
        p.sources[0].frames = 4410000;
        p.tracks[0].clips = (0..1000)
            .map(|n| ImportClip {
                name: "frame".into(),
                source: "s".into(),
                start: Rational(n * 1001, 24000),
                end: Rational((n + 1) * 1001, 24000),
                offset: Rational(n * 1001, 24000),
            })
            .collect();
        let s = build_session(p).unwrap().session;
        let clips = s.tracks[0].clips();
        for pair in clips.windows(2) {
            assert_eq!(pair[0].end(), pair[1].start);
        }
        assert_eq!(clips[999].end(), 1839338);
        assert_eq!(clips.iter().map(|c| c.length).sum::<i64>(), 1839338);
    }
    #[test]
    fn invalid_windows_and_metadata_are_rejected() {
        let mut p = plan();
        p.tracks[0].clips[0].offset = Rational(9, 1);
        assert!(build_session(p).is_err());
        let mut p = plan();
        p.sources[0].sample_rate = 44100;
        assert!(build_session(p).is_err());
        assert!(Rational(1, 0).samples(48000).is_err());
        assert!(Rational(i64::MAX, 1).samples(48000).is_err());
        assert!(Rational(-1, 1).samples(48000).is_err());
    }
    #[test]
    fn overlap_is_refused_by_default_and_kept_when_the_plan_allows_it() {
        let stacked = || {
            let mut p = plan();
            p.tracks[0].clips.push(ImportClip {
                name: "stack".into(),
                source: "s".into(),
                start: Rational(2, 1),
                end: Rational(4, 1),
                offset: Rational(0, 1),
            });
            p
        };
        assert!(build_session(stacked()).is_err(), "the strict edit-list contract must refuse overlap");
        let mut p = stacked();
        p.allow_overlapping_clips = true;
        let s = build_session(p).unwrap().session;
        let clips = s.tracks[0].clips();
        assert_eq!(clips.len(), 2);
        assert!(clips[0].range().overlaps(&clips[1].range()), "the stacked clip must keep its overlap");
        // Positive length stays mandatory even when overlap is allowed.
        let mut p = stacked();
        p.allow_overlapping_clips = true;
        p.tracks[0].clips[0].end = p.tracks[0].clips[0].start;
        assert!(build_session(p).is_err());
    }
    #[test]
    fn stored_inserts_land_bypassed_on_their_slots_and_overflow_is_reported() {
        let mut p = plan();
        let mut params = BTreeMap::new();
        params.insert("gain_db".to_string(), 3.5f32);
        p.tracks[0].inserts = vec![
            ImportInsert {
                slot: 2,
                plugin: "DVerb".into(),
                vendor: "com.example maker".into(),
                preset: "Vocal Plate".into(),
                kind: "effect".into(),
                stored_active: Some(true),
                stored_bypass: Some(false),
                params,
            },
            ImportInsert {
                slot: 11,
                plugin: "ExtendedSlot".into(),
                vendor: String::new(),
                preset: String::new(),
                kind: String::new(),
                stored_active: None,
                stored_bypass: None,
                params: BTreeMap::new(),
            },
        ];
        let imported = build_session(p).unwrap();
        let track = &imported.session.tracks[0];
        assert!(track.mixer.inserts[0].is_none() && track.mixer.inserts[1].is_none(), "earlier slots stay empty");
        let ins = track.mixer.inserts[2].as_ref();
        assert!(ins.is_some(), "slot C keeps the stored insert");
        let ins = ins.unwrap();
        assert_eq!(ins.plugin, "DVerb");
        assert_eq!(ins.preset, "Vocal Plate");
        assert_eq!(ins.params.get("gain_db"), Some(&3.5));
        assert!(ins.bypass && !ins.active, "a stored active bit never makes an unconvertible insert run");
        assert!(imported.report.warnings.iter().any(|w| w.contains("ExtendedSlot")), "a slot beyond capacity is reported");
    }
    #[test]
    fn timeline_records_land_on_the_session() {
        let mut p = plan();
        p.tempo_changes = vec![TempoChange { tick: 0, bpm: 120.0 }, TempoChange { tick: 3840, bpm: 90.0 }];
        p.meter_changes = vec![MeterChange { tick: 3840, numerator: 6, denominator: 8 }];
        p.markers = vec![
            ImportMarker {
                number: 1,
                name: "Intro".into(),
                kind: "marker".into(),
                unit: "ticks".into(),
                start: 0,
                end: 3840,
                comments: String::new(),
            },
            ImportMarker {
                number: 2,
                name: "Chorus".into(),
                kind: "selection".into(),
                unit: "samples".into(),
                start: 48000,
                end: 96000,
                comments: "vocal".into(),
            },
            ImportMarker { number: 2, name: "Dupe".into(), kind: "marker".into(), unit: "ticks".into(), start: 0, end: 0, comments: String::new() },
        ];
        p.key_signatures = vec![ImportKey { tick: 3840, key: "F# minor".into() }];
        let imported = build_session(p).unwrap();
        let s = &imported.session;
        assert!(s.tempo.tempos().iter().any(|t| t.tick == 3840 && (t.bpm - 90.0).abs() < 1e-9), "the tempo change reaches the map");
        assert!(s.tempo.meters().iter().any(|m| m.numerator == 6 && m.denominator == 8), "the meter change reaches the map");
        // 3840 ticks at 120 BPM and 48 kHz is exactly two seconds.
        assert_eq!(s.markers.len(), 2, "the repeated marker number is dropped");
        assert!(imported.report.warnings.iter().any(|w| w.contains("Dupe")), "the dropped marker is reported");
        let intro = s.markers.iter().find(|m| m.name == "Intro").unwrap();
        assert_eq!((intro.start, intro.end), (0, 96000), "tick markers convert through the tempo map");
        let chorus = s.markers.iter().find(|m| m.name == "Chorus").unwrap();
        assert_eq!((chorus.start, chorus.end, chorus.kind, chorus.comments.as_str()), (48000, 96000, MarkerKind::Selection, "vocal"));
        assert!(s.key_signatures.iter().any(|(pos, key)| *pos == 96000 && key == "F# minor"), "the key signature converts to a sample position");
    }
    #[test]
    fn out_of_range_tempo_changes_are_reported_not_applied() {
        let mut p = plan();
        p.tempo_changes = vec![TempoChange { tick: 0, bpm: 5000.0 }];
        let imported = build_session(p).unwrap();
        assert!(imported.report.warnings.iter().any(|w| w.contains("was not applied")), "an invalid tempo change warns");
        assert_eq!(imported.session.tempo.tempo_at_tick(0), 120.0, "the default tempo stays");
    }
    #[test]
    fn stereo_names_and_order_are_preserved() {
        let mut p = plan();
        p.sources[0].channels = 2;
        p.tracks[0].channels = 2;
        p.tracks.push(ImportTrack { name: "DX".into(), channels: 1, clips: vec![], inserts: vec![] });
        let s = build_session(p).unwrap().session;
        assert_eq!(s.tracks.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(), vec!["DX", "DX"]);
        assert_eq!(s.tracks[0].channels(), 2);
    }
}
