//! Placement-block mapping for the session generations whose structure the vendored
//! `ptx-format` reader decodes (MIT; see `crates/ptx-format/LICENSE.txt` and `ATTRIBUTION.md`).
//!
//! Where the skeleton scan in [`crate::ptx`] has to infer track assignment and positions from
//! record shapes, this module reads the session's own placement blocks: every audio track's
//! playlist names its regions, and every placement carries a sample position, a muted flag and a
//! link to a region whose media offset and length are stored in the file. The plan is built from
//! those facts instead of name matching. Every track row of the session survives the import:
//! a track whose playlist holds no importable clip stays on the plan as an empty track. The
//! position formulas are the ones the vendored reader's
//! upstream project verified against real sessions: a clip starts at `clip_start_samples` when the
//! placement carries one, else at its sample position (values of 10^12 and above carry a bias that
//! is subtracted) minus the region's sync offset.
//!
//! The session's own timeline records ride along: the tempo change map, the meter changes, the
//! memory locations (markers and stored selections) and the key signatures reach the plan, and
//! tick-only placement positions are converted to samples with that same tempo map.
//!
//! The mixer travels with the placement blocks. Every track row of the session reaches the plan
//! with its kind and its inactive bit; its mixer strip keeps the fader, the per-channel panner
//! values and the mute state (a single lane point is the static state, a longer lane rides as
//! automation, converted through the session's tempo map when its time base is ticks), the output
//! route and the send slots. Route names resolve the way the vendored reader's upstream project
//! verified against real sessions: the master rows' outputs and the main-output name shapes go to
//! the main output, hardware-shaped names go to hardware, and the rest become buses of the plan,
//! named after the aux rows that feed them.
//!
//! A track's alternate playlists ride too: every playlist the session stores as an alternative of
//! an audio track's playlist arrives as a playlist of the imported track, its placements converted
//! exactly like the active playlist's. The main playlist stays the active one.
//!
//! What is counted and reported but never imported: muted audio clips (the source DAW does not
//! play them), fade shapes, group references, tick-only placements of a session without a tempo
//! map, and the whole of any playlist no track row references (an orphan playlist has no track to
//! host it).
//!
//! The MIDI records travel too. A MIDI track's playlist stores one placement per region; each
//! region holds a chunk of notes, controllers and SysEx. The chunk's sub-tick units (960,000 per
//! quarter note) become the session model's ticks (960); the placement's sample position, or its
//! tick position converted through the session's tempo map, places the clip, and the region's own
//! length gives it its length. A looped region unrolls into its copies the way the engine's loop
//! command makes them — the copies share one loop-group id. Muted MIDI placements arrive muted.
//!
//! # Untrusted input
//! The reader bounds everything itself; every counter here only tallies entries the reader
//! returned, and every placement is cross-checked against the resolved media (`offset + length`
//! must fit the source frames) before it reaches the plan.
use std::collections::{HashMap, HashSet};

use ptx_format::decode::PtxDocument;
use ptx_format::decode::clips::{AudioPlacement, ClipLoop, MidiPlacement, Region};
use ptx_format::decode::midi::MidiChunk;
use ptx_format::decode::mixer::Strip;
use ptx_format::decode::plugins::Insert as PtxInsert;
use ptx_format::decode::tracks::{Track, TrackPlaylists};

use crate::ptx::{SkipCounts, name_candidates, row_stem};
use crate::{
    ImportBus, ImportClip, ImportInsert, ImportKey, ImportLane, ImportMarker, ImportMidi, ImportMidiCtrl, ImportMidiNote, ImportMidiSysex,
    ImportMixer, ImportPlaylist, ImportPoint, ImportRoute, ImportSend, ImportTrack, Media, MeterChange, Rational, TempoChange,
};
use soundcraft_time::MAX_POSITION;
use std::collections::BTreeMap;

/// Sample positions at or above this value carry the bias the placement blocks store.
const SAMPLE_BIAS: i64 = 1_000_000_000_000;

/// A looped MIDI region unrolls into at most this many copies; a session storing more keeps the
/// count it can afford, and the excess is reported.
const MAX_LOOP_COPIES: u32 = 64;

/// The MIDI placement tally, reported in the import warnings. `clip_imported` on the plan keeps the
/// audio placements only, so these counts stay here rather than joining the shared skip buckets.
#[derive(Debug, Default)]
struct MidiStats {
    clips: usize,
    notes: usize,
    ctrls: usize,
    sysex: usize,
    loops: usize,
    capped: usize,
    muted: usize,
    unknown_kind: usize,
    orphan: usize,
    no_content: usize,
    overflow: usize,
}

/// The structure the placement blocks yielded, in the shape `read_ptx` needs.
pub(crate) struct KitStructure {
    pub tracks_total: usize,
    pub import_tracks: Vec<ImportTrack>,
    pub warnings: Vec<String>,
    pub clip_total: usize,
    pub clip_imported: usize,
    /// MIDI clips that reached the plan; kept out of `clip_imported` so the audio placement
    /// invariant (every playlist entry classified exactly once) holds.
    pub midi_clips: usize,
    pub counts: SkipCounts,
    pub tempo_changes: Vec<TempoChange>,
    pub meter_changes: Vec<MeterChange>,
    pub markers: Vec<ImportMarker>,
    pub key_signatures: Vec<ImportKey>,
    pub buses: Vec<ImportBus>,
}

/// Decode the raw session bytes with the vendored reader and map the result. `None` when the
/// reader cannot decode the file at all (an older generation, or hostile bytes); the caller then
/// falls back to the skeleton scan.
pub(crate) fn map_structure(data: &[u8], sources: &[Media], hz: u32) -> Option<KitStructure> {
    let doc = ptx_format::decode::decode_bytes("session.ptx", data).ok()?;
    Some(map_document(&doc, sources, hz))
}

fn map_document(doc: &PtxDocument, sources: &[Media], hz: u32) -> KitStructure {
    let mut by_stem: HashMap<String, usize> = HashMap::new();
    for (i, s) in sources.iter().enumerate() {
        by_stem.entry(row_stem(&s.name)).or_insert(i);
    }
    let playlists = playlist_lookup(doc);
    let (active_of, active_names) = active_playlists(doc, &playlists);

    let mut counts = SkipCounts::default();
    let mut import_tracks: Vec<ImportTrack> = Vec::new();
    let mut taken_names: HashSet<String> = HashSet::new();
    let mut clip_imported = 0usize;
    let mut inserts_total = 0usize;
    let mut orphan_names: Vec<String> = Vec::new();
    let mut midi_stats = MidiStats::default();
    let mut next_loop = 0u64;
    // Alternate playlists placed as playlists of their track; the name set keeps every placement
    // classified exactly once (a name another track already consumed as its active playlist, or
    // that an earlier track's alternates consumed, is never placed twice).
    let mut alt_names: HashSet<String> = HashSet::new();
    let mut alt_playlists_total = 0usize;
    // The session's own tempo change map converts tick-only placement positions to samples.
    let tempo_refs: Vec<(u64, f64)> = doc.tempo_used.iter().map(|t| (t.ticks, t.bpm)).collect();
    let ctx = PlaceCtx { doc, sources, hz, by_stem: &by_stem, tempo_refs: &tempo_refs };

    // Mixer strips key off the track index they were stored against; each track takes its first
    // strip, the one the session stores as its main strip.
    let mut strips_by_track: HashMap<usize, Vec<&Strip>> = HashMap::new();
    for s in &doc.strips {
        if let Some(ti) = s.track {
            strips_by_track.entry(ti).or_default().push(s);
        }
    }
    // Route names resolve against the names the session itself uses: the master rows' outputs are
    // the main output, and the aux rows' inputs name the internal buses they feed.
    let main_outs: HashSet<String> = doc.tracks.iter().filter(|t| t.kind == 5).filter_map(|t| t.output.clone()).collect();
    let mut aux_inputs: HashMap<String, u16> = HashMap::new();
    for t in doc.tracks.iter().filter(|t| t.kind == 2 || t.track_type == "RoutingFolder") {
        if let Some(name) = &t.input {
            aux_inputs.entry(name.clone()).or_insert(if t.stereo { 2 } else { 1 });
        }
    }
    let mut bus_formats: BTreeMap<String, u16> = BTreeMap::new();

    let mut sends_total = 0usize;
    for (index, track) in doc.tracks.iter().enumerate() {
        // Every track row survives, even one whose playlist is missing or empty: the imported
        // layout mirrors the session's own track list. The playlist lookup stays with the audio
        // rows, so a non-audio row sharing a name cannot take a clip.
        let (placed_channels, mut placed) = if track.kind == 0 {
            match active_of.get(&track.name) {
                Some(entries) => place_playlist(&ctx, entries, &mut counts),
                None => (None, Vec::new()),
            }
        } else {
            (None, Vec::new())
        };
        clip_imported += placed.len();
        // A MIDI track's playlist rows index the placement list the route names and the MIDI
        // placements share, so `active_index` picks its placements directly.
        if let Some(TrackPlaylists::Midi { active_index, .. }) = doc.track_playlists.get(&track.name) {
            placed.extend(place_midi(doc.placements.get(*active_index), doc, hz, &tempo_refs, &mut next_loop, &mut midi_stats));
        }
        let channels = placed_channels.unwrap_or(if track.stereo { 2 } else { 1 });
        let alt_playlists = if track.kind == 0 {
            place_alternates(&ctx, track, channels, &playlists, &active_names, &mut alt_names, &mut counts)
        } else {
            Vec::new()
        };
        alt_playlists_total += alt_playlists.len();
        clip_imported += alt_playlists.iter().map(|p| p.clips.len()).sum::<usize>();
        inserts_total += track.inserts.as_ref().map_or(0, Vec::len);
        let strip = strips_by_track.get(&index).and_then(|v| v.first()).copied();
        let (mixer, automation) = match strip {
            Some(s) => strip_mixer(s, track.stereo, hz, &tempo_refs),
            None => (None, Vec::new()),
        };
        let output = resolve_route(track.output.as_deref(), &main_outs, &aux_inputs, &mut bus_formats, channels);
        let sends = strip.map_or_else(Vec::new, |s| send_slots(s, &main_outs, &aux_inputs, &mut bus_formats));
        sends_total += sends.len();
        import_tracks.push(ImportTrack {
            name: unique_name(&track.name, &mut taken_names),
            channels,
            clips: placed,
            inserts: track_inserts(track, doc),
            kind: kind_name(track.kind).to_string(),
            inactive: track.active == Some(false),
            output,
            mixer,
            sends,
            automation,
            playlists: alt_playlists,
        });
    }

    // Every playlist entry is classified exactly once: the active and alternate playlists placed
    // above, and the playlists no track row references.
    let mut clip_total = 0usize;
    for (name, entries) in &playlists {
        clip_total += entries.len();
        if active_names.contains(name) || alt_names.contains(name) {
            continue;
        }
        counts.orphan_playlist += entries.len();
        if orphan_names.len() < 8 {
            orphan_names.push(name.clone());
        }
    }

    let mut warnings = vec![format!(
        "The plan carries {} track(s) and {} placed clip(s), read from the session's own placement blocks: a clip starts at its sample position minus its region sync offset and reads its media from its region offset. The tempo change map, meter changes, markers and key signatures were imported with the session. Muted audio clips, fades, group references, stereo-pair twins and orphan playlists are counted and reported, not imported.",
        import_tracks.len(),
        clip_imported
    )];
    let routed = import_tracks.iter().filter(|t| t.output.is_some()).count();
    if routed > 0 || !bus_formats.is_empty() {
        warnings.push(format!(
            "{routed} track output(s) were routed by the session's own route names and {} internal bus(es) were created for the routes that name one.",
            bus_formats.len()
        ));
    }
    let mixer_strips = import_tracks.iter().filter(|t| t.mixer.is_some()).count();
    if mixer_strips > 0 || sends_total > 0 {
        warnings.push(format!(
            "{mixer_strips} mixer strip(s) and {sends_total} send(s) kept their stored state: a single lane point is the static fader/pan/mute, a longer lane rides as automation; a send follows the main pan."
        ));
    }
    if counts.muted > 0 {
        warnings.push(format!("{} muted clip(s) were not imported: the source DAW does not play them.", counts.muted));
    }
    if counts.tick_converted > 0 {
        warnings.push(format!(
            "{} placement(s) carry only a tick position; the session's tempo change map converted them to samples and placed them.",
            counts.tick_converted
        ));
    }
    if counts.tick_position > 0 {
        warnings.push(format!(
            "{} placement(s) carry only a tick position and the session stores no tempo map to convert them with, so they are reported, not placed.",
            counts.tick_position
        ));
    }
    if counts.orphan_playlist > 0 {
        let listed = if orphan_names.len() == 8 { format!("{}, ...", orphan_names.join(", ")) } else { orphan_names.join(", ") };
        warnings.push(format!(
            "{} placement(s) sit in playlist(s) no track row references ({listed}) and have no track to land on.",
            counts.orphan_playlist
        ));
    }
    if alt_playlists_total > 0 {
        warnings.push(format!(
            "{alt_playlists_total} alternate playlist(s) were imported as additional playlists of their tracks; the main playlist stays the active one."
        ));
    }
    if inserts_total > 0 {
        warnings.push(format!(
            "{inserts_total} insert plugin(s) were preserved as bypassed representations on the tracks that held them: the session keeps each plugin name, manufacturer, preset and its numeric parameters, but another product's plugin audio state cannot be recreated here, so none of them runs until it is replaced."
        ));
    }
    if let Some(midi_warning) = midi_warning(&midi_stats) {
        warnings.push(midi_warning);
    }

    // A source tick spans 1/1000 of a session-model tick (the file stores 960,000 ticks per
    // quarter note, the session model 960), so the timeline records travel in the session's own
    // units and the plan stays format-neutral.
    let tick_ratio = (ptx_format::primitives::TPQ_U64 / soundcraft_time::TICKS_PER_QUARTER as u64).max(1);
    let tempo_changes: Vec<TempoChange> = doc.tempo_used.iter().map(|t| TempoChange { tick: t.ticks / tick_ratio, bpm: t.bpm }).collect();
    let meter_changes: Vec<MeterChange> =
        doc.meter_used.iter().map(|m| MeterChange { tick: m.ticks / tick_ratio, numerator: m.numerator, denominator: m.denominator }).collect();
    let to_samples = |v: u64| (ptx_format::primitives::ticks_to_seconds(v as f64, &tempo_refs) * f64::from(hz)).max(0.0) as u64;
    let markers: Vec<ImportMarker> = doc
        .markers
        .iter()
        .map(|m| {
            let (start, end) = if m.unit == "ticks" { (to_samples(m.ticks), to_samples(m.end)) } else { (m.samples.unwrap_or(m.ticks), m.end) };
            ImportMarker {
                number: u32::from(m.number),
                name: m.name.clone(),
                kind: m.kind.as_str().map(str::to_string).unwrap_or_default(),
                unit: "samples".to_string(),
                start,
                end,
                comments: m.comment.clone().unwrap_or_default(),
            }
        })
        .collect();
    let key_signatures: Vec<ImportKey> = doc.key_signatures.iter().map(|k| ImportKey { tick: k.ticks / tick_ratio, key: k.key.clone() }).collect();
    let buses: Vec<ImportBus> = bus_formats.into_iter().map(|(name, channels)| ImportBus { name, channels }).collect();

    KitStructure {
        tracks_total: doc.tracks.len(),
        import_tracks,
        warnings,
        clip_total,
        clip_imported,
        midi_clips: midi_stats.clips,
        counts,
        tempo_changes,
        meter_changes,
        markers,
        key_signatures,
        buses,
    }
}

/// The MIDI import report: the imported content tallies and every bucket that did not reach the
/// plan. `None` when nothing about MIDI happened at all.
fn midi_warning(stats: &MidiStats) -> Option<String> {
    if stats.notes == 0
        && stats.ctrls == 0
        && stats.sysex == 0
        && stats.orphan == 0
        && stats.no_content == 0
        && stats.overflow == 0
        && stats.unknown_kind == 0
    {
        return None;
    }
    let mut w = format!(
        "{} MIDI clip(s) were imported with {} note(s), {} controller event(s) and {} SysEx packet(s); the session's sub-tick units (960,000 per quarter note) became the session model's ticks.",
        stats.clips, stats.notes, stats.ctrls, stats.sysex
    );
    if stats.loops > 0 {
        w.push_str(&format!(" {} looped region(s) unrolled into copies sharing one loop-group id each.", stats.loops));
    }
    if stats.muted > 0 {
        w.push_str(&format!(" {} placement(s) arrived muted, as stored.", stats.muted));
    }
    if stats.capped > 0 {
        w.push_str(&format!(" {} loop(s) store more than {} copies; the excess was not unrolled.", stats.capped, MAX_LOOP_COPIES));
    }
    if stats.unknown_kind > 0 {
        w.push_str(&format!(" {} controller lane(s) carry a kind the session model does not know and were left out.", stats.unknown_kind));
    }
    if stats.orphan > 0 {
        w.push_str(&format!(" {} placement(s) name a region the session does not store and were reported, not placed.", stats.orphan));
    }
    if stats.no_content > 0 {
        w.push_str(&format!(" {} region(s) reference no MIDI list in the session and were reported, not placed.", stats.no_content));
    }
    if stats.overflow > 0 {
        w.push_str(&format!(" {} placement(s) fall outside the session time limit and were reported, not placed.", stats.overflow));
    }
    Some(w)
}

/// The session's numeric track kind becomes the plan's kind name. A kind the plan does not know
/// lands as an aux row: it has no playlist and no clip, and the aux row keeps whatever mixer
/// state its strip stored.
fn kind_name(kind: u16) -> &'static str {
    match kind {
        0 => "audio",
        1 => "midi",
        2 => "aux",
        5 => "master",
        7 => "instrument",
        9 => "vca",
        11 => "folder",
        _ => "aux",
    }
}

/// A lane value in tenths of a dB: the source stores "-inf" as -1440, and the plan keeps it as
/// the -144 dB floor of the session model.
fn tenths_db(tenths: i16) -> f64 {
    if tenths <= -1440 { -144.0 } else { f64::from(tenths) / 10.0 }
}

/// A lane pan value: the source stores hundredths of full scale, the plan stores the panner's
/// -1..1 range.
fn pan_value(raw: i16) -> f64 {
    (f64::from(raw) / 100.0).clamp(-1.0, 1.0)
}

/// Resolve one route name into a plan route. The heuristics are the ones the vendored reader's
/// upstream project verified against real sessions: the master rows' outputs and the main-output
/// name shapes go to the main output, hardware-shaped names that no aux row feeds go to hardware,
/// and everything else to a bus — created in the plan's bus list with the channel count of the
/// aux row that names it as input, or the routing track's own layout. `None` when the row stored
/// no route name at all: the track keeps whatever output the destination already gives it.
fn resolve_route(
    raw: Option<&str>,
    main_outs: &HashSet<String>,
    aux_inputs: &HashMap<String, u16>,
    bus_formats: &mut BTreeMap<String, u16>,
    default_channels: u16,
) -> Option<ImportRoute> {
    let name = raw.map(str::trim).filter(|s| !s.is_empty())?;
    let lower = name.to_ascii_lowercase();
    if lower == "none" || lower == "no output" || lower == "no input" {
        return Some(ImportRoute::None);
    }
    if bus_formats.contains_key(name) {
        return Some(ImportRoute::Bus { name: name.to_string() });
    }
    let aux_input = aux_inputs.contains_key(name);
    let speaker_shaped = lower.contains("speakers") || lower.contains("headphones") || lower.contains("built-in") || lower.contains("aggregate");
    if main_outs.contains(name)
        || lower == "out 1-2"
        || lower == "main"
        || lower.starts_with("out 1")
        || lower.contains("main out")
        || (!aux_input && speaker_shaped)
    {
        return Some(ImportRoute::Main);
    }
    if !aux_input && (lower.starts_with("in ") || lower.starts_with("out ") || lower.starts_with("mic") || lower.starts_with("line")) {
        return Some(ImportRoute::Hardware(name.to_string()));
    }
    // The bus layout comes from the aux row that feeds it; a route no aux row names falls back to
    // the routing track's own layout.
    let channels = aux_inputs.get(name).copied().unwrap_or(default_channels);
    bus_formats.entry(name.to_string()).or_insert(channels);
    Some(ImportRoute::Bus { name: name.to_string() })
}

/// The static mixer state of one strip and its automation lanes. The source stores the current
/// fader, panner and mute as the lane's first point, so a single-point lane is the static state
/// and a longer lane rides as automation. A lane time base of ticks converts through the
/// session's own tempo change map; a sample time base carries sample positions.
fn strip_mixer(strip: &Strip, stereo: bool, hz: u32, tempo_refs: &[(u64, f64)]) -> (Option<ImportMixer>, Vec<ImportLane>) {
    let is_ticks = strip.lane_time_base.as_deref() == Some("ticks");
    let at = |t: u64| {
        if is_ticks { (ptx_format::primitives::ticks_to_seconds(t as f64, tempo_refs) * f64::from(hz)).max(0.0) as u64 } else { t }
    };
    let mut mixer = ImportMixer { volume_db: None, pan: Vec::new(), mute: None };
    let mut lanes: Vec<ImportLane> = Vec::new();
    mixer.volume_db = match strip.volume_db {
        Some(v) if v.is_finite() => Some(v.max(-144.0)),
        Some(_) => Some(-144.0),
        None => strip.volume.first().map(|&(_, t)| tenths_db(t)),
    };
    if strip.volume.len() > 1 {
        lanes.push(ImportLane {
            param: "volume".to_string(),
            points: strip.volume.iter().map(|&(t, v)| ImportPoint { at: at(t), value: tenths_db(v) }).collect(),
        });
    }
    if let Some(&(_, p0)) = strip.pan.first() {
        mixer.pan.push(pan_value(p0));
        if stereo && let Some(&(_, p1)) = strip.pan2.first() {
            mixer.pan.push(pan_value(p1));
        }
    }
    if strip.pan.len() > 1 {
        lanes.push(ImportLane {
            param: "pan".to_string(),
            points: strip.pan.iter().map(|&(t, v)| ImportPoint { at: at(t), value: pan_value(v) }).collect(),
        });
    }
    if stereo && strip.pan2.len() > 1 {
        lanes.push(ImportLane {
            param: "pan2".to_string(),
            points: strip.pan2.iter().map(|&(t, v)| ImportPoint { at: at(t), value: pan_value(v) }).collect(),
        });
    }
    if let Some(&(_, m)) = strip.mute.first() {
        mixer.mute = Some(m > 0);
    }
    if strip.mute.len() > 1 {
        lanes.push(ImportLane {
            param: "mute".to_string(),
            points: strip.mute.iter().map(|&(t, v)| ImportPoint { at: at(t), value: if v > 0 { 1.0 } else { 0.0 } }).collect(),
        });
    }
    let mixer = if mixer.volume_db.is_none() && mixer.pan.is_empty() && mixer.mute.is_none() { None } else { Some(mixer) };
    (mixer, lanes)
}

/// The send strips of one track, in the order the session stores them. A send whose target
/// resolves to no output is skipped, the way the source stores it. The level is the stored
/// volume, the "-inf" sentinel becomes the plan's -144 dB floor, and a missing volume falls back
/// to the first lane point (full scale when there is none).
fn send_slots(
    strip: &Strip,
    main_outs: &HashSet<String>,
    aux_inputs: &HashMap<String, u16>,
    bus_formats: &mut BTreeMap<String, u16>,
) -> Vec<ImportSend> {
    strip
        .sends
        .iter()
        .flatten()
        .enumerate()
        .filter_map(|(position, snd)| {
            let target = resolve_route(snd.output.as_deref(), main_outs, aux_inputs, bus_formats, 2)?;
            if target == ImportRoute::None {
                return None;
            }
            let level_db = match snd.volume_db {
                Some(v) if v.is_finite() => v.max(-144.0),
                Some(_) => -144.0,
                None => snd.volume.first().map(|&(_, t)| tenths_db(t)).unwrap_or(0.0),
            };
            Some(ImportSend {
                slot: u16::try_from(position).unwrap_or(u16::MAX),
                target,
                level_db,
                mute: snd.mute.first().is_some_and(|&(_, v)| v > 0),
                pre_fader: snd.post_fader == Some(false),
            })
        })
        .collect()
}

/// The playlist entries per playlist name, in the trust order the vendored reader's upstream
/// project established: per-channel blocks first (channel 0 plus the fades of the other
/// channels), then typed playlists, then the raw placement map.
fn playlist_lookup(doc: &PtxDocument) -> HashMap<String, Vec<AudioPlacement>> {
    let mut out: HashMap<String, Vec<AudioPlacement>> = HashMap::new();
    for (name, channels) in &doc.audio_channels {
        let mut parsed = channels.iter().filter_map(|v| serde_json::from_value::<Vec<AudioPlacement>>(v.clone()).ok());
        let Some(mut primary) = parsed.next() else { continue };
        for extra in parsed {
            for entry in extra {
                let dup = entry.kind.as_str() == Some("fade")
                    && primary.iter().any(|p| p.kind.as_str() == Some("fade") && p.samples == entry.samples && p.ticks == entry.ticks);
                if !dup {
                    primary.push(entry);
                }
            }
        }
        if !primary.is_empty() {
            out.insert(name.clone(), primary);
        }
    }
    for (name, entries) in &doc.audio_playlists {
        out.entry(name.clone()).or_insert_with(|| entries.clone());
    }
    for (name, raw) in &doc.audio_placements {
        let parsed: Vec<AudioPlacement> = raw.iter().filter_map(|v| serde_json::from_value::<AudioPlacement>(v.clone()).ok()).collect();
        if !parsed.is_empty() {
            out.entry(name.clone()).or_insert(parsed);
        }
    }
    out
}

/// For every audio track, the playlist entries its active playlist holds, and the set of playlist
/// names those lookups consumed. The active name comes from the track's playlist row; when that
/// row is missing or anomalous the track's own name is the last candidate (a session may name its
/// playlist like its track).
fn active_playlists(doc: &PtxDocument, playlists: &HashMap<String, Vec<AudioPlacement>>) -> (HashMap<String, Vec<AudioPlacement>>, HashSet<String>) {
    let mut out: HashMap<String, Vec<AudioPlacement>> = HashMap::new();
    let mut used: HashSet<String> = HashSet::new();
    for track in doc.tracks.iter().filter(|t| t.kind == 0) {
        let names: Vec<String> = match doc.track_playlists.get(&track.name) {
            Some(TrackPlaylists::Audio { active, .. }) if !active.is_empty() => vec![active.clone()],
            _ => Vec::new(),
        };
        let candidates = names.into_iter().chain(std::iter::once(track.name.clone()));
        if let Some((name, entries)) = candidates.filter_map(|n| playlists.get_key_value(n.as_str())).next() {
            out.insert(track.name.clone(), entries.clone());
            used.insert(name.clone());
        }
    }
    (out, used)
}

/// The read-only session context one playlist placement needs: the document, its media, the sample
/// rate, the stem lookup and the tempo change map.
struct PlaceCtx<'a> {
    doc: &'a PtxDocument,
    sources: &'a [Media],
    hz: u32,
    by_stem: &'a HashMap<String, usize>,
    tempo_refs: &'a [(u64, f64)],
}

/// The track's alternate playlists, each placed exactly like the active playlist and carried as a
/// playlist of the imported track. A name another track already consumes (as its active playlist,
/// or through an earlier track's alternates) places once; an alternate whose clips do not match
/// the track's layout is reported, never placed — the builder would refuse the mix.
fn place_alternates(
    ctx: &PlaceCtx,
    track: &Track,
    channels: u16,
    playlists: &HashMap<String, Vec<AudioPlacement>>,
    active_names: &HashSet<String>,
    alt_names: &mut HashSet<String>,
    counts: &mut SkipCounts,
) -> Vec<ImportPlaylist> {
    let PlaceCtx { doc, .. } = ctx;
    let Some(TrackPlaylists::Audio { alternates, .. }) = doc.track_playlists.get(&track.name) else { return Vec::new() };
    let mut out: Vec<ImportPlaylist> = Vec::new();
    for alt in alternates {
        if active_names.contains(&alt.name) || !alt_names.insert(alt.name.clone()) {
            continue;
        }
        let Some(entries) = playlists.get(&alt.name) else { continue };
        let (alt_channels, clips) = place_playlist(ctx, entries, counts);
        if !clips.is_empty() && alt_channels != Some(channels) {
            counts.channel_mismatch += clips.len();
            continue;
        }
        if !clips.is_empty() {
            out.push(ImportPlaylist { name: alt.name.clone(), clips });
        }
    }
    out
}

/// Place one playlist's entries on one track, returning the track's channel layout (when at
/// least one clip placed) and the clips. Every entry is tallied into exactly one bucket; a
/// placement whose region window does not fit the media is reported, never guessed.
fn place_playlist(ctx: &PlaceCtx, entries: &[AudioPlacement], counts: &mut SkipCounts) -> (Option<u16>, Vec<ImportClip>) {
    let PlaceCtx { doc, sources, hz, by_stem, tempo_refs } = *ctx;
    let audio_regions: Vec<&Region> = doc.regions.iter().filter(|r| r.list.is_none()).collect();
    let mut placed: Vec<ImportClip> = Vec::new();
    let mut placed_windows: HashSet<(i64, String)> = HashSet::new();
    let mut track_channels: Option<u16> = None;
    for entry in entries {
        match entry.kind.as_str() {
            Some("fade") => {
                counts.fade += 1;
                continue;
            }
            Some("group") => {
                counts.group += 1;
                continue;
            }
            Some("clip") => {}
            _ => {
                counts.unrecognized += 1;
                continue;
            }
        }
        if entry.muted {
            counts.muted += 1;
            continue;
        }
        let Some(region) = audio_regions.get(usize::from(entry.index)) else {
            counts.no_media += 1;
            continue;
        };
        let start = match placement_start(entry, Some(region)) {
            Ok(start) => start,
            Err(()) => match tick_position_start(entry, tempo_refs, Some(*region), hz) {
                // The session's own tempo change map converted the tick position to samples.
                Some(start) => {
                    counts.tick_converted += 1;
                    start
                }
                None => {
                    counts.tick_position += 1;
                    continue;
                }
            },
        };
        let Some(si) = region_source(region, &doc.audio_file_stems, by_stem) else {
            counts.no_media += 1;
            continue;
        };
        // The window check above keeps `region.start` inside the source frames, so the frame
        // count cast below cannot overflow.
        if region.length == 0 || region.start.saturating_add(region.length) > sources[si].frames || start < 0 {
            counts.unverified += 1;
            continue;
        }
        // A stereo pair stored as .L and .R halves reads the same window twice, over one stereo
        // file or over two mono files; the pair is one clip here, and the twin is counted, not
        // stacked. The key is the position plus the region stem without its channel letter.
        let mut pair_stem = row_stem(&region.name);
        for letter in [".l", ".r"] {
            if let Some(head) = pair_stem.strip_suffix(letter) {
                pair_stem = head.to_string();
                break;
            }
        }
        if !placed_windows.insert((start, pair_stem)) {
            counts.pair_duplicate += 1;
            continue;
        }
        let end = start + region.length as i64;
        if end > MAX_POSITION {
            counts.overflow += 1;
            continue;
        }
        match track_channels {
            None => track_channels = Some(sources[si].channels),
            Some(ch) if ch != sources[si].channels => {
                counts.channel_mismatch += 1;
                continue;
            }
            Some(_) => {}
        }
        let name = if region.name.is_empty() { entry.clip_name.clone().unwrap_or_default() } else { region.name.clone() };
        placed.push(ImportClip {
            name: if name.is_empty() { format!("clip-{}", placed.len() + 1) } else { name },
            source: sources[si].key.clone(),
            start: Rational(start, i64::from(hz)),
            end: Rational(end, i64::from(hz)),
            offset: Rational(region.start as i64, i64::from(hz)),
            midi: None,
            muted: false,
            loop_id: None,
        });
    }
    (track_channels, placed)
}

/// Where a clip placement starts, in samples: `clip_start_samples` verbatim when present (the
/// upstream reader verified that field carries an absolute start), else the sample position with
/// the bias subtracted, minus the region sync offset. `Err(())` means only a tick position exists.
fn placement_start(entry: &AudioPlacement, region: Option<&Region>) -> Result<i64, ()> {
    if let Some(start) = entry.clip_start_samples {
        return Ok(start);
    }
    let Some(samples) = entry.samples else { return Err(()) };
    let sync = region.and_then(|r| r.sync_offset).and_then(|s| i64::try_from(s).ok()).unwrap_or(0);
    let plain = if samples >= SAMPLE_BIAS { samples - SAMPLE_BIAS } else { samples };
    Ok(plain - sync)
}

/// Where a tick-only placement starts, in samples: the session's own tempo change map converts the
/// tick position to seconds (the same integration the vendored reader performs), which becomes
/// samples at the session rate, minus the region sync offset. `None` when the placement carries no
/// tick, the session stores no tempo map, or the conversion exceeds the session time limit.
fn tick_position_start(entry: &AudioPlacement, tempo_refs: &[(u64, f64)], region: Option<&Region>, hz: u32) -> Option<i64> {
    let ticks = entry.ticks?;
    if tempo_refs.is_empty() {
        return None;
    }
    let sec = ptx_format::primitives::ticks_to_seconds(ticks as f64, tempo_refs);
    // The float-to-int cast saturates, so an absurd tempo map lands outside the limit below.
    let start = (sec * f64::from(hz)).round() as i64;
    if !(0..=MAX_POSITION).contains(&start) {
        return None;
    }
    let sync = region.and_then(|r| r.sync_offset).and_then(|s| i64::try_from(s).ok()).unwrap_or(0);
    Some(start - sync)
}

/// A source tick becomes a session-model tick: the file stores 960,000 ticks per quarter note, the
/// session model 960, so one source tick is one thousandth of a model tick. The conversion rounds,
/// matching the vendored reader's upstream project.
fn model_ticks(ticks: u64) -> u64 {
    let ratio = (ptx_format::primitives::TPQ_U64 / soundcraft_time::TICKS_PER_QUARTER as u64).max(1);
    ticks.saturating_add(ratio / 2) / ratio
}

/// One MIDI chunk as plan data. Notes and controllers keep the session model's field clamps (pitch
/// and program 0..127, velocity 1..127), every tick passes through [`model_ticks`], a stored
/// bank/program list becomes the bank-select and program-change events that encode it, and an MPE
/// curve assigns its channel to the note it starts and carries its points on that channel.
fn midi_payload(chunk: &MidiChunk, stats: &mut MidiStats) -> ImportMidi {
    let mut midi = ImportMidi { notes: Vec::new(), ctrls: Vec::new(), sysex: Vec::new() };
    for &[start, key, length, velocity] in &chunk.notes {
        midi.notes.push(ImportMidiNote {
            start: model_ticks(start),
            pitch: key.min(127) as u8,
            length: model_ticks(length),
            velocity: velocity.clamp(1, 127) as u8,
            channel: 0,
        });
        stats.notes += 1;
    }
    for ctrl in &chunk.controllers {
        let Some(kind) = ctrl.kind.as_str() else {
            stats.unknown_kind += 1;
            continue;
        };
        if kind == "program" && ctrl.program_banks.as_ref().is_some_and(|banks| !banks.is_empty()) {
            for bank in ctrl.program_banks.iter().flatten() {
                let tick = model_ticks(bank.ticks);
                for (number, value) in [(0u8, bank.bank_msb), (32, bank.bank_lsb)] {
                    midi.ctrls.push(ImportMidiCtrl { tick, kind: "controller".to_string(), number, value: value.min(127) as i32, channel: 0 });
                    stats.ctrls += 1;
                }
                midi.ctrls.push(ImportMidiCtrl { tick, kind: "program".to_string(), number: 0, value: bank.program.min(127) as i32, channel: 0 });
                stats.ctrls += 1;
            }
            continue;
        }
        push_ctrl_points(&mut midi, kind, ctrl.number, &ctrl.points, 0, stats);
    }
    for curve in &chunk.mpe_curves {
        let channel = curve.mpe_channel.saturating_sub(1).min(15);
        let key = curve.key.min(127);
        let note_start = model_ticks(curve.note_start);
        for note in &mut midi.notes {
            if note.start == note_start && note.pitch == key {
                note.channel = channel;
            }
        }
        let Some(kind) = curve.kind.as_str() else {
            stats.unknown_kind += 1;
            continue;
        };
        push_ctrl_points(&mut midi, kind, curve.number, &curve.points, channel, stats);
    }
    for (tick, hex) in &chunk.sysex {
        midi.sysex.push(ImportMidiSysex { tick: model_ticks(*tick), data: hex.clone() });
        stats.sysex += 1;
    }
    midi
}

fn push_ctrl_points(midi: &mut ImportMidi, kind: &str, number: u8, points: &[[i64; 2]], channel: u8, stats: &mut MidiStats) {
    for &[raw_tick, raw_value] in points {
        let tick = u64::try_from(raw_tick.max(0)).unwrap_or(u64::MAX);
        midi.ctrls.push(ImportMidiCtrl {
            tick: model_ticks(tick),
            kind: kind.to_string(),
            number,
            value: i32::try_from(raw_value).unwrap_or(0),
            channel,
        });
        stats.ctrls += 1;
    }
}

/// Place one MIDI track's placements: one clip per placement, its region's chunk converted by
/// [`midi_payload`], its position the stored sample position (bias removed) or its tick position
/// through the session's tempo map, its length the region's own length. A looped region unrolls
/// into its copies the way the engine's loop command makes them: the copies share one loop-group id.
fn place_midi(
    entries: Option<&Vec<MidiPlacement>>,
    doc: &PtxDocument,
    hz: u32,
    tempo_refs: &[(u64, f64)],
    next_loop: &mut u64,
    stats: &mut MidiStats,
) -> Vec<ImportClip> {
    let mut out = Vec::new();
    let Some(entries) = entries else { return out };
    let midi_regions: Vec<&Region> = doc.regions.iter().filter(|r| r.list.is_some()).collect();
    let ticks_to_samples = |ticks: u64| (ptx_format::primitives::ticks_to_seconds(ticks as f64, tempo_refs) * f64::from(hz)) as i64;
    for mp in entries {
        let Some(region) = midi_regions.get(usize::from(mp.region)) else {
            stats.orphan += 1;
            continue;
        };
        let Some(list) = region.list.and_then(|l| usize::try_from(l).ok()).and_then(|i| doc.midi_lists.get(i)) else {
            stats.no_content += 1;
            continue;
        };
        let payload = midi_payload(list, stats);
        let start = match mp.samples {
            Some(s) => {
                if s >= SAMPLE_BIAS {
                    s - SAMPLE_BIAS
                } else {
                    s
                }
            }
            None => ticks_to_samples(mp.ticks.unwrap_or(0)),
        };
        let length = ticks_to_samples(region.length).max(1);
        let (iter_samples, count) = match &mp.loop_info {
            Some(lp) => {
                stats.loops += 1;
                if lp.count > MAX_LOOP_COPIES {
                    stats.capped += 1;
                }
                (loop_iter_samples(lp, length, ticks_to_samples), i64::from(lp.count.clamp(1, MAX_LOOP_COPIES)))
            }
            None => (length, 1),
        };
        if !(0..=MAX_POSITION).contains(&start) || start.saturating_add(iter_samples.saturating_mul(count)) > MAX_POSITION {
            stats.overflow += 1;
            continue;
        }
        if mp.muted {
            stats.muted += 1;
        }
        let loop_id = mp.loop_info.as_ref().map(|_| {
            *next_loop = next_loop.saturating_add(1);
            *next_loop
        });
        let name = if region.name.is_empty() { format!("clip-{}", out.len() + 1) } else { region.name.clone() };
        for i in 0..count {
            let clip_start = start.saturating_add(iter_samples.saturating_mul(i));
            out.push(ImportClip {
                name: name.clone(),
                source: String::new(),
                start: Rational(clip_start, i64::from(hz)),
                end: Rational(clip_start.saturating_add(iter_samples), i64::from(hz)),
                offset: Rational(0, 1),
                midi: Some(payload.clone()),
                muted: mp.muted,
                loop_id,
            });
            stats.clips += 1;
        }
    }
    out
}

/// The sample length of one loop iteration: the stored iteration samples win, then the iteration
/// ticks, then the trim ticks converted through the session's tempo map, then the region's own
/// length. Every source falls back to at least one sample.
fn loop_iter_samples(lp: &ClipLoop, base_len: i64, ticks_to_samples: impl Fn(u64) -> i64) -> i64 {
    if let Some(&s) = lp.iter_samples.as_ref().filter(|&&v| v > 0) {
        return i64::try_from(s).unwrap_or(base_len).max(1);
    }
    if let Some(&t) = lp.iter_ticks.as_ref().filter(|&&v| v > 0) {
        return ticks_to_samples(t).max(1);
    }
    if let Some(&t) = lp.trim_ticks.as_ref().filter(|&&v| v > 0) {
        return ticks_to_samples(t).max(1);
    }
    base_len.max(1)
}

/// The source a region reads: the stem the session lists the region under (by index), else the
/// region name resolved through the same candidate stems the skeleton scan uses.
fn region_source(region: &Region, stems: &[String], by_stem: &HashMap<String, usize>) -> Option<usize> {
    if let Some(stem) = region.file_index.and_then(|fi| stems.get(fi))
        && let Some(&si) = by_stem.get(&row_stem(stem))
    {
        return Some(si);
    }
    let name = row_stem(&region.name);
    name_candidates(&name).into_iter().find_map(|c| by_stem.get(&c).copied())
}

/// The insert-slot plugins one audio track stored, in the order the session's own slot list
/// holds them. Nothing is invented: the name is the session's plugin-table name, else the state
/// name stored on the slot, else the slot letter (reported as a positional label). The stored
/// active/bypass bits ride along for the report; the plan builder turns every representation
/// bypassed, because another product's plugin state cannot be converted here.
fn track_inserts(track: &Track, doc: &PtxDocument) -> Vec<ImportInsert> {
    let Some(list) = &track.inserts else { return Vec::new() };
    list.iter()
        .enumerate()
        .map(|(position, ins)| {
            let slot = slot_index(ins, position);
            let named = [ins.plugin.as_deref(), Some(ins.name.as_str())].into_iter().flatten().find(|s| !s.is_empty());
            let plugin = named.map_or_else(|| format!("Insert {}", char::from(b'A' + (slot as u8 % 26))), str::to_string);
            let kind = ins
                .table_index
                .and_then(|ti| doc.plugins.as_ref().and_then(|pt| pt.get(usize::from(ti))))
                .and_then(|entry| entry.kind.as_ref().and_then(serde_json::Value::as_str))
                .unwrap_or_default();
            ImportInsert {
                slot,
                plugin,
                vendor: ins.vendor_id.clone(),
                preset: ins.preset.clone().unwrap_or_default(),
                kind: kind.to_string(),
                stored_active: ins.active,
                stored_bypass: ins.bypass,
                params: numeric_params(&ins.params),
            }
        })
        .collect()
}

/// The slot index of one stored insert: the vendored reader writes the slot letter ("a".."j") for
/// the first ten slots and an integer index for extended ones; anything else keeps its list
/// position, which is the slot order the session stores.
fn slot_index(ins: &PtxInsert, position: usize) -> u16 {
    let idx = match &ins.slot {
        serde_json::Value::String(s) => s.as_bytes().first().filter(|b| (b'a'..=b'j').contains(b)).map_or(position, |b| usize::from(*b - b'a')),
        serde_json::Value::Number(n) => n.as_u64().map_or(position, |v| usize::try_from(v).unwrap_or(position)),
        _ => position,
    };
    u16::try_from(idx).unwrap_or(u16::MAX)
}

/// The numeric parameters of one stored insert; booleans and strings are dropped rather than
/// recast into a number the session never stored.
fn numeric_params(params: &BTreeMap<String, serde_json::Value>) -> BTreeMap<String, f32> {
    params.iter().filter_map(|(k, v)| v.as_f64().map(|f| (k.clone(), f as f32))).collect()
}

fn unique_name(name: &str, taken: &mut HashSet<String>) -> String {
    if taken.insert(name.to_string()) {
        return name.to_string();
    }
    let mut n = 2;
    loop {
        let candidate = format!("{name}-{n}");
        if taken.insert(candidate.clone()) {
            return candidate;
        }
        n += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ptx_format::decode::timeline::{SessionFormat, SessionSettings, TimelineInfo};
    use std::collections::BTreeMap;

    fn audio_track(name: &str, kind: u16, stereo: bool) -> Track {
        Track {
            name: name.to_string(),
            list_name: String::new(),
            kind,
            track_type: String::new(),
            stereo,
            id: String::new(),
            number: 0,
            format: None,
            folder: None,
            output: None,
            stem_index: None,
            active: None,
            record_enable: None,
            automation_mode: None,
            user_delay: None,
            comment: None,
            height_code: None,
            solo: None,
            hidden: None,
            elastic_mode: None,
            elastic_params: None,
            timebase: None,
            mpe: None,
            inserts: None,
            input_path: None,
            input: None,
            input_type: None,
            colour: None,
        }
    }

    /// A document with one audio region ("kick", 4800 frames) listed under stem "kick.wav".
    fn doc_with(
        tracks: Vec<Track>,
        track_playlists: BTreeMap<String, TrackPlaylists>,
        audio_playlists: Vec<(String, Vec<AudioPlacement>)>,
    ) -> PtxDocument {
        PtxDocument {
            file: "session.ptx".to_string(),
            tracks,
            markers: Vec::new(),
            tempo: Vec::new(),
            tempo_copies: 0,
            tempo_second: Vec::new(),
            tempo_used: Vec::new(),
            meter: Vec::new(),
            meter_second: Vec::new(),
            meter_used: Vec::new(),
            regions: vec![Region {
                name: "kick".to_string(),
                flag: 0,
                extra: 0,
                w: [0; 4],
                sync_offset: None,
                start: 0,
                length: 4800,
                time_stamp: 0,
                clip_gain_index: None,
                clip_gain: None,
                list: None,
                file_index: Some(0),
            }],
            placements: Vec::new(),
            strips: Vec::new(),
            umids: BTreeMap::new(),
            audio_file_stems: vec!["kick.wav".to_string()],
            audio_file_exts: BTreeMap::new(),
            version: None,
            format: SessionFormat::default(),
            timeline: TimelineInfo::default(),
            session_settings: SessionSettings::default(),
            plugins: None,
            settings_files: None,
            write_enables: None,
            playlists: Vec::new(),
            clip_gains: Vec::new(),
            clip_gain_lanes: Vec::new(),
            audio_placements: BTreeMap::new(),
            fades: Vec::new(),
            audio_playlists,
            audio_channels: BTreeMap::new(),
            clip_groups: BTreeMap::new(),
            clip_group_playlists: Vec::new(),
            clip_group_regions: Vec::new(),
            midi_lists: Vec::new(),
            groups: Vec::new(),
            group_details: Vec::new(),
            track_playlists,
            key_signatures: Vec::new(),
            warnings: Vec::new(),
        }
    }

    fn strip(track: usize, output: Option<&str>) -> Strip {
        Strip {
            output: output.map(str::to_string),
            stem_index: None,
            volume: Vec::new(),
            pan: Vec::new(),
            pan2: Vec::new(),
            volume_db: None,
            lfe: Vec::new(),
            lfe_db: None,
            mute: Vec::new(),
            active: None,
            record_enable: None,
            dest_path: None,
            post_fader: None,
            lane_time_base: None,
            channel: None,
            track: Some(track),
            sends: None,
        }
    }

    fn kick_source() -> Media {
        Media {
            key: "ptx-0".to_string(),
            name: "kick.wav".to_string(),
            path: "kick.wav".to_string(),
            channels: 1,
            frames: 48_000,
            sample_rate: 48_000,
        }
    }

    #[test]
    fn each_clip_lands_on_its_own_track_and_every_track_row_survives() {
        // The Kick track's active playlist places one clip; the stereo Bus track has no playlist
        // row at all and must still reach the plan; the aux row (kind 2) has no audio playlist
        // either, but every track row of the session reaches the plan with its kind.
        let tracks = vec![audio_track("Kick", 0, false), audio_track("Bus", 0, true), audio_track("Verb", 2, true)];
        let mut track_playlists = BTreeMap::new();
        track_playlists
            .insert("Kick".to_string(), TrackPlaylists::Audio { active: "Kick".to_string(), channel_playlists: vec![0], alternates: Vec::new() });
        let doc = doc_with(tracks, track_playlists, vec![("Kick".to_string(), vec![entry(Some(96_000), None)])]);
        let kit = map_document(&doc, &[kick_source()], 48_000);

        assert_eq!(kit.import_tracks.len(), 3, "every track row reaches the plan: {:?}", kit.import_tracks);
        let kick = kit.import_tracks.iter().find(|t| t.name == "Kick").expect("Kick track");
        assert_eq!(kick.clips.len(), 1, "the clip lands on the track its playlist names");
        assert_eq!(kick.channels, 1);
        assert_eq!(kick.kind, "audio");
        let Rational(start, hz) = kick.clips[0].start;
        assert_eq!(start / hz, 2, "the clip keeps its stored position");
        let bus = kit.import_tracks.iter().find(|t| t.name == "Bus").expect("Bus track");
        assert!(bus.clips.is_empty());
        assert_eq!(bus.channels, 2, "an empty stereo track keeps its channel layout");
        let verb = kit.import_tracks.iter().find(|t| t.name == "Verb").expect("Verb track");
        assert_eq!(verb.kind, "aux");
        assert!(verb.clips.is_empty(), "a non-audio row never places a playlist");
    }

    #[test]
    fn alternate_playlists_place_as_playlists_of_their_track() {
        // The Kick track stores an alternate playlist "Kick.01" next to its active one; both
        // place, and the alternate rides as a playlist of the imported track.
        let mut track_playlists = BTreeMap::new();
        track_playlists.insert(
            "Kick".to_string(),
            TrackPlaylists::Audio {
                active: "Kick".to_string(),
                channel_playlists: vec![0],
                alternates: vec![ptx_format::decode::tracks::AudioPlaylistAlt { name: "Kick.01".to_string(), channel_playlists: vec![1] }],
            },
        );
        let doc = doc_with(
            vec![audio_track("Kick", 0, false)],
            track_playlists,
            vec![("Kick".to_string(), vec![entry(Some(96_000), None)]), ("Kick.01".to_string(), vec![entry(Some(192_000), None)])],
        );
        let kit = map_document(&doc, &[kick_source()], 48_000);

        let kick = kit.import_tracks.iter().find(|t| t.name == "Kick").expect("Kick track");
        assert_eq!(kick.clips.len(), 1, "the active playlist still places its own clip");
        assert_eq!(kick.playlists.len(), 1, "the alternate becomes a playlist of the track");
        assert_eq!(kick.playlists[0].name, "Kick.01");
        let Rational(start, hz) = kick.playlists[0].clips[0].start;
        assert_eq!(start / hz, 4, "the alternate placement keeps its stored position");
        assert_eq!(kit.clip_imported, 2, "both placements count as placed");
        assert_eq!(kit.clip_total, kit.clip_imported, "every entry is classified exactly once");
        assert!(kit.warnings.iter().any(|w| w.contains("alternate playlist")), "{:?}", kit.warnings);
    }

    #[test]
    fn an_alternate_name_another_track_consumes_places_once_and_a_muted_alternate_stays_a_bucket() {
        // "Snare" is Snare's active playlist and appears in Kick's alternate list: it must place
        // exactly once. A muted alternate placement stays in its reported bucket and creates no
        // playlist.
        let mut track_playlists = BTreeMap::new();
        track_playlists.insert(
            "Kick".to_string(),
            TrackPlaylists::Audio {
                active: "Kick".to_string(),
                channel_playlists: vec![0],
                alternates: vec![
                    ptx_format::decode::tracks::AudioPlaylistAlt { name: "Snare".to_string(), channel_playlists: vec![] },
                    ptx_format::decode::tracks::AudioPlaylistAlt { name: "Kick.02".to_string(), channel_playlists: vec![] },
                ],
            },
        );
        track_playlists
            .insert("Snare".to_string(), TrackPlaylists::Audio { active: "Snare".to_string(), channel_playlists: vec![0], alternates: Vec::new() });
        let mut muted = entry(Some(48_000), None);
        muted.muted = true;
        let doc = doc_with(
            vec![audio_track("Kick", 0, false), audio_track("Snare", 0, false)],
            track_playlists,
            vec![
                ("Kick".to_string(), vec![entry(Some(96_000), None)]),
                ("Snare".to_string(), vec![entry(Some(48_000), None)]),
                ("Kick.02".to_string(), vec![muted]),
            ],
        );
        let kit = map_document(&doc, &[kick_source()], 48_000);

        let kick = kit.import_tracks.iter().find(|t| t.name == "Kick").expect("Kick track");
        assert!(kick.playlists.is_empty(), "a consumed or muted alternate creates no playlist");
        assert_eq!(kick.clips.len(), 1);
        let snare = kit.import_tracks.iter().find(|t| t.name == "Snare").expect("Snare track");
        assert_eq!(snare.clips.len(), 1);
        assert_eq!(kit.counts.muted, 1, "the muted alternate placement stays in its bucket");
        assert_eq!(kit.clip_total, 3);
        assert_eq!(kit.clip_imported + kit.counts.muted, kit.clip_total, "the classification invariant holds");
    }

    #[test]
    fn strips_carry_mixer_state_routing_and_sends() {
        // Kick (audio, mono) routes to "Verb Bus" and holds one muted send into it; the aux row
        // "Verb" names "Verb Bus" as its input; the master row's output is the main output and the
        // row is stored inactive.
        let mut kick = audio_track("Kick", 0, false);
        kick.output = Some("Verb Bus".to_string());
        let mut verb = audio_track("Verb", 2, true);
        verb.input = Some("Verb Bus".to_string());
        let mut master = audio_track("Main", 5, false);
        master.output = Some("Out 1-2".to_string());
        master.active = Some(false);
        let mut doc = doc_with(vec![kick, verb, master], BTreeMap::new(), Vec::new());
        let mut kick_strip = strip(0, Some("Verb Bus"));
        kick_strip.volume_db = Some(-6.0);
        kick_strip.volume = vec![(0, -60)];
        kick_strip.pan = vec![(0, -50)];
        kick_strip.mute = vec![(0, 0)];
        let mut send = strip(0, Some("Verb Bus"));
        send.volume_db = Some(-12.0);
        send.mute = vec![(0, 1)];
        send.post_fader = Some(true);
        kick_strip.sends = Some(vec![send]);
        doc.strips = vec![kick_strip, strip(2, Some("Out 1-2"))];
        let kit = map_document(&doc, &[kick_source()], 48_000);

        let kick = kit.import_tracks.iter().find(|t| t.name == "Kick").expect("Kick track");
        let mixer = kick.mixer.as_ref().expect("the strip's static state reaches the plan");
        assert_eq!(mixer.volume_db, Some(-6.0));
        assert_eq!(mixer.pan, vec![-0.5], "a mono row keeps its single panner");
        assert_eq!(mixer.mute, Some(false));
        assert!(kick.automation.is_empty(), "a single lane point is the static state, not automation");
        assert_eq!(kick.output, Some(ImportRoute::Bus { name: "Verb Bus".to_string() }));
        assert_eq!(kick.sends.len(), 1);
        assert_eq!(kick.sends[0].target, ImportRoute::Bus { name: "Verb Bus".to_string() });
        assert_eq!(kick.sends[0].level_db, -12.0);
        assert!(kick.sends[0].mute);
        assert!(!kick.sends[0].pre_fader, "a post-fader send stays post-fader");
        let verb = kit.import_tracks.iter().find(|t| t.name == "Verb").expect("Verb track");
        assert_eq!(verb.kind, "aux");
        assert!(verb.mixer.is_none(), "a row without a strip carries no static state");
        let main = kit.import_tracks.iter().find(|t| t.name == "Main").expect("Main track");
        assert_eq!(main.kind, "master");
        assert!(main.inactive, "the stored inactive bit rides along");
        assert_eq!(main.output, Some(ImportRoute::Main));
        assert_eq!(kit.buses.len(), 1, "the bus the routes name is created once");
        assert_eq!((kit.buses[0].name.as_str(), kit.buses[0].channels), ("Verb Bus", 2), "the bus takes the aux row's layout");
    }

    #[test]
    fn stereo_panners_pair_and_a_ticks_lane_converts_to_samples() {
        // A stereo row's strip carries both panner lanes (the wide-stereo default pair); a
        // two-point volume lane in ticks rides as automation, converted through the session's
        // tempo map: 9,600,000 ticks are ten quarter notes, five seconds at 120 BPM.
        let mut doc = doc_with(vec![audio_track("Bus", 0, true)], BTreeMap::new(), Vec::new());
        doc.tempo_used = vec![tempo(0, 120.0)];
        let mut s = strip(0, None);
        s.pan = vec![(0, -100)];
        s.pan2 = vec![(0, 100)];
        s.volume = vec![(0, 0), (9_600_000, -600)];
        s.lane_time_base = Some("ticks".to_string());
        doc.strips = vec![s];
        let kit = map_document(&doc, &[kick_source()], 48_000);

        let bus = kit.import_tracks.iter().find(|t| t.name == "Bus").expect("Bus track");
        let mixer = bus.mixer.as_ref().expect("the strip's static state");
        assert_eq!(mixer.pan, vec![-1.0, 1.0]);
        assert_eq!(mixer.volume_db, Some(0.0), "with no stored fader the first lane point is the static state");
        let vol = bus.automation.iter().find(|l| l.param == "volume").expect("volume lane");
        assert_eq!(vol.points.len(), 2);
        assert_eq!(vol.points[1].value, -60.0);
        assert_eq!(vol.points[1].at, 240_000, "five seconds at 48 kHz");
    }

    #[test]
    fn route_names_resolve_by_the_upstream_heuristics() {
        let mut main_outs = HashSet::new();
        main_outs.insert("Mix Bus".to_string());
        let mut aux_inputs = HashMap::new();
        aux_inputs.insert("Lead".to_string(), 2u16);
        let mut bus_formats = BTreeMap::new();
        let mut route = |raw: Option<&str>| resolve_route(raw, &main_outs, &aux_inputs, &mut bus_formats, 2);
        assert_eq!(route(None), None, "a row with no output name stores no route");
        assert_eq!(route(Some("  ")), None, "a blank name stores no route");
        assert_eq!(route(Some("none")), Some(ImportRoute::None));
        assert_eq!(route(Some("Mix Bus")), Some(ImportRoute::Main), "the master rows' outputs are the main output");
        assert_eq!(route(Some("Out 1-2")), Some(ImportRoute::Main));
        assert_eq!(route(Some("Built-in Output 1-2")), Some(ImportRoute::Main));
        assert_eq!(route(Some("Mic Input")), Some(ImportRoute::Hardware("Mic Input".to_string())));
        assert_eq!(route(Some("Lead")), Some(ImportRoute::Bus { name: "Lead".to_string() }), "an aux input name is a bus");
        assert_eq!(route(Some("FX Return")), Some(ImportRoute::Bus { name: "FX Return".to_string() }));
        assert_eq!(route(Some("Lead")), Some(ImportRoute::Bus { name: "Lead".to_string() }), "the same name keeps one bus");
        assert_eq!(bus_formats.len(), 2, "each bus is created once");
        assert_eq!(bus_formats["Lead"], 2, "the bus takes the aux row's layout");
    }

    fn ptx_insert(slot: serde_json::Value, state_name: &str, plugin: Option<&str>) -> PtxInsert {
        PtxInsert {
            slot,
            multi_mono: false,
            ids: None,
            state_format: None,
            name: state_name.to_string(),
            active: Some(true),
            params: BTreeMap::from([("gain_db".to_string(), serde_json::json!(3.5)), ("phase_invert".to_string(), serde_json::json!(true))]),
            values: None,
            values_i32: None,
            automation: Vec::new(),
            automation_params: None,
            bypass: Some(false),
            table_index: Some(0),
            settings_index: None,
            plugin: plugin.map(str::to_string),
            vendor_id: "com.example maker".to_string(),
            stock: true,
            settings_file: None,
            preset: Some("Vocal Plate".to_string()),
        }
    }

    #[test]
    fn stored_inserts_keep_their_slot_order_names_and_numeric_params() {
        // The Kick track stored two insert slots: one whose plugin table entry names it, one with
        // no names at all (the slot letter is the positional label); the Bus track stored none.
        let mut kick = audio_track("Kick", 0, false);
        kick.inserts = Some(vec![ptx_insert(serde_json::json!("a"), "Big Vocal", Some("DVerb")), ptx_insert(serde_json::json!("b"), "", None)]);
        let bus = audio_track("Bus", 0, true);
        let mut track_playlists = BTreeMap::new();
        track_playlists
            .insert("Kick".to_string(), TrackPlaylists::Audio { active: "Kick".to_string(), channel_playlists: vec![0], alternates: Vec::new() });
        let mut doc = doc_with(vec![kick, bus], track_playlists, Vec::new());
        doc.plugins = Some(vec![ptx_format::decode::plugins::PluginTableEntry {
            index: 0,
            name: Some("DVerb".to_string()),
            vendor_id: "com.example maker".to_string(),
            kind: Some(serde_json::json!("effect")),
            codes: Vec::new(),
        }]);
        let kit = map_document(&doc, &[kick_source()], 48_000);

        let kick = kit.import_tracks.iter().find(|t| t.name == "Kick").unwrap();
        assert_eq!(kick.inserts.len(), 2, "both stored slots survive the import");
        assert_eq!(kick.inserts[0].slot, 0);
        assert_eq!(kick.inserts[0].plugin, "DVerb", "the plugin table name wins over the state name");
        assert_eq!(kick.inserts[0].vendor, "com.example maker");
        assert_eq!(kick.inserts[0].preset, "Vocal Plate");
        assert_eq!(kick.inserts[0].kind, "effect");
        assert_eq!(kick.inserts[0].params.get("gain_db"), Some(&3.5f32));
        assert!(!kick.inserts[0].params.contains_key("phase_invert"), "a boolean is not recast into a number");
        assert_eq!(kick.inserts[1].slot, 1);
        assert_eq!(kick.inserts[1].plugin, "Insert B", "a nameless slot keeps its position as a label");
        assert_eq!(kick.inserts[1].stored_active, Some(true));
        let bus = kit.import_tracks.iter().find(|t| t.name == "Bus").unwrap();
        assert!(bus.inserts.is_empty());
        assert!(kit.warnings.iter().any(|w| w.contains("insert plugin")), "the preserved representations are reported");
    }

    fn region(name: &str, sync_offset: Option<u64>, file_index: Option<usize>) -> Region {
        Region {
            name: name.to_string(),
            flag: 0,
            extra: 0,
            w: [0; 4],
            sync_offset,
            start: 0,
            length: 0,
            time_stamp: 0,
            clip_gain_index: None,
            clip_gain: None,
            list: None,
            file_index,
        }
    }

    fn entry(samples: Option<i64>, clip_start: Option<i64>) -> AudioPlacement {
        AudioPlacement {
            kind: serde_json::json!("clip"),
            sub: 0,
            index: 0,
            muted: false,
            link: 0,
            loop_info: None,
            ticks: None,
            samples,
            clip_name: None,
            clip_length: None,
            sync_offset: None,
            clip_start_samples: clip_start,
            group_id: None,
            member_playlist_index: None,
        }
    }

    #[test]
    fn a_biased_sample_position_loses_the_bias_and_the_sync_offset() {
        // 10^12 + 44100 encodes position 44100 behind the bias; the region's sync offset shifts
        // the audible start.
        let e = entry(Some(SAMPLE_BIAS + 44100), None);
        let reg = region("x", Some(2205), None);
        assert_eq!(placement_start(&e, Some(&reg)), Ok(44100 - 2205));
    }

    #[test]
    fn an_absolute_clip_start_wins_and_a_tick_only_placement_is_a_gap() {
        assert_eq!(placement_start(&entry(Some(999), Some(123)), None), Ok(123));
        let mut tick_only = entry(None, None);
        tick_only.ticks = Some(5);
        assert_eq!(placement_start(&tick_only, None), Err(()));
    }

    fn tick_entry(ticks: u64) -> AudioPlacement {
        let mut e = entry(None, None);
        e.ticks = Some(ticks);
        e
    }

    fn tempo(ticks: u64, bpm: f64) -> ptx_format::decode::timeline::TempoEvent {
        ptx_format::decode::timeline::TempoEvent { ticks, bpm, bpm_exact: bpm }
    }

    fn kick_with(entries: Vec<AudioPlacement>, tempo_used: Vec<ptx_format::decode::timeline::TempoEvent>) -> PtxDocument {
        let mut track_playlists = BTreeMap::new();
        track_playlists
            .insert("Kick".to_string(), TrackPlaylists::Audio { active: "Kick".to_string(), channel_playlists: vec![0], alternates: Vec::new() });
        let mut doc = doc_with(vec![audio_track("Kick", 0, false)], track_playlists, vec![("Kick".to_string(), entries)]);
        doc.tempo_used = tempo_used;
        doc
    }

    #[test]
    fn a_tick_only_placement_converts_with_the_session_tempo_map() {
        // 9,600,000 source ticks are ten quarter notes: five seconds at 120 BPM, 240000 samples
        // at 48 kHz.
        let doc = kick_with(vec![tick_entry(9_600_000)], vec![tempo(0, 120.0)]);
        let kit = map_document(&doc, &[kick_source()], 48_000);
        assert_eq!(kit.counts.tick_converted, 1);
        let kick = kit.import_tracks.iter().find(|t| t.name == "Kick").expect("Kick track");
        assert_eq!(kick.clips.len(), 1, "the converted placement reaches the plan");
        let Rational(start, hz) = kick.clips[0].start;
        assert_eq!(start / hz, 5, "the clip starts at the converted second");
    }

    #[test]
    fn a_tick_only_placement_without_a_tempo_map_stays_a_reported_gap() {
        let doc = kick_with(vec![tick_entry(9_600_000)], Vec::new());
        let kit = map_document(&doc, &[kick_source()], 48_000);
        assert_eq!(kit.counts.tick_position, 1);
        assert_eq!(kit.counts.tick_converted, 0);
        let kick = kit.import_tracks.iter().find(|t| t.name == "Kick").expect("Kick track");
        assert!(kick.clips.is_empty(), "nothing is placed without a tempo map");
        assert!(kit.warnings.iter().any(|w| w.contains("no tempo map")), "the gap is reported");
    }

    #[test]
    fn timeline_records_ride_to_the_plan() {
        let mut doc = kick_with(Vec::new(), vec![tempo(0, 120.0)]);
        doc.meter_used = vec![ptx_format::decode::timeline::MeterEvent { ticks: 3_840_000, bar: 1, numerator: 6, denominator: 8 }];
        doc.markers = vec![
            ptx_format::decode::timeline::Marker {
                number: 1,
                name: "Intro".to_string(),
                ticks: 0,
                flags: String::new(),
                kind: serde_json::json!("marker"),
                is_marker: true,
                unit: "ticks".to_string(),
                samples: None,
                end: 3_840_000,
                comment: None,
            },
            ptx_format::decode::timeline::Marker {
                number: 2,
                name: "Chorus".to_string(),
                ticks: 96_000,
                flags: String::new(),
                kind: serde_json::json!("selection"),
                is_marker: false,
                unit: "samples".to_string(),
                samples: Some(48_000),
                end: 96_000,
                comment: Some("vocal".to_string()),
            },
        ];
        doc.key_signatures = vec![ptx_format::decode::timeline::KeySignature { ticks: 0, key: "C".to_string(), major: true, sharps: 0 }];
        let kit = map_document(&doc, &[kick_source()], 48_000);

        // Source ticks become session-model ticks (960,000 per quarter in the file, 960 in the
        // session): the meter lands on the one-bar line; the tick marker converts to two seconds.
        assert_eq!(kit.tempo_changes, vec![TempoChange { tick: 0, bpm: 120.0 }]);
        assert_eq!(kit.meter_changes, vec![MeterChange { tick: 3840, numerator: 6, denominator: 8 }]);
        let intro = kit.markers.iter().find(|m| m.name == "Intro").expect("Intro marker");
        assert_eq!((intro.number, intro.kind.as_str(), intro.unit.as_str(), intro.start, intro.end), (1, "marker", "samples", 0, 96_000));
        let chorus = kit.markers.iter().find(|m| m.name == "Chorus").expect("Chorus marker");
        assert_eq!((chorus.kind.as_str(), chorus.start, chorus.comments.as_str()), ("selection", 48_000, "vocal"));
        assert_eq!(kit.key_signatures, vec![ImportKey { tick: 0, key: "C".into() }]);
    }

    #[test]
    fn a_region_resolves_through_its_stem_list_and_falls_back_to_name_candidates() {
        let mut by_stem = HashMap::new();
        by_stem.insert("kick".to_string(), 3usize);
        // No stem list: the region name "Kick.L" resolves through the ".L"-stripping candidates.
        assert_eq!(region_source(&region("Kick.L", None, None), &[], &by_stem), Some(3));
        // A stem list wins over the name: index 0 is "kick.wav".
        let reg = region("other", None, Some(0));
        assert_eq!(region_source(&reg, &["kick.wav".to_string()], &by_stem), Some(3));
    }

    use ptx_format::decode::midi::{MidiChunk, MidiController, MpeCurve, ProgramBank};

    fn midi_chunk() -> MidiChunk {
        MidiChunk {
            notes: vec![[0, 62, 384_000, 100], [4_800_000, 64, 960_000, 0]],
            controllers: vec![
                MidiController { kind: serde_json::json!("pitch_bend"), number: 0, points: vec![[0, 0], [960_000, 8192]], program_banks: None },
                MidiController {
                    kind: serde_json::json!("program"),
                    number: 0,
                    points: Vec::new(),
                    program_banks: Some(vec![ProgramBank { ticks: 0, program: 5, bank_msb: 1, bank_lsb: 2 }]),
                },
                // A lane the reader could not name stays numeric: it must not reach the plan.
                MidiController { kind: serde_json::Value::from(9), number: 0, points: vec![[0, 1]], program_banks: None },
            ],
            mpe_curves: vec![MpeCurve {
                kind: serde_json::json!("pitch_bend"),
                number: 0,
                mpe_channel: 2,
                key: 64,
                velocity: 100,
                note_start: 4_800_000,
                points: vec![[0, 100]],
            }],
            sysex: vec![(0, "f07f".to_string())],
        }
    }

    fn midi_placement(samples: Option<i64>, ticks: Option<u64>, muted: bool, loop_info: Option<ClipLoop>) -> MidiPlacement {
        MidiPlacement { region: 0, ticks, samples, muted, loop_info }
    }

    fn loop_info(count: u32, iter_ticks: Option<u64>) -> ClipLoop {
        ClipLoop {
            mode: 0,
            bars: 0,
            beats: 0,
            ticks: 0,
            count,
            unit: "ticks".to_string(),
            trim_ticks: None,
            iter_ticks,
            trim_samples: None,
            iter_samples: None,
            raw: String::new(),
        }
    }

    /// A document whose MIDI track "Keys" holds one MIDI region ("In_Piano", 3,840,000 source ticks
    /// = 2 seconds at 120 BPM) over one chunk, placed at the given placements.
    fn midi_doc(placements: Vec<Vec<MidiPlacement>>) -> PtxDocument {
        let mut doc = doc_with(vec![audio_track("Keys", 1, false)], BTreeMap::new(), Vec::new());
        doc.regions.push(Region {
            name: "In_Piano".to_string(),
            flag: 0,
            extra: 0,
            w: [0; 4],
            sync_offset: None,
            start: 0,
            length: 3_840_000,
            time_stamp: 0,
            clip_gain_index: None,
            clip_gain: None,
            list: Some(0),
            file_index: None,
        });
        doc.midi_lists = vec![midi_chunk()];
        doc.track_playlists =
            BTreeMap::from([("Keys".to_string(), TrackPlaylists::Midi { active: "Keys".to_string(), active_index: 0, alternates: Vec::new() })]);
        doc.placements = placements;
        doc.tempo_used = vec![tempo(0, 120.0)];
        doc
    }

    #[test]
    fn a_midi_placement_becomes_a_clip_carrying_its_chunks_sequence() {
        let doc = midi_doc(vec![vec![midi_placement(Some(SAMPLE_BIAS + 96_000), None, false, None)]]);
        let kit = map_document(&doc, &[kick_source()], 48_000);

        let keys = kit.import_tracks.iter().find(|t| t.name == "Keys").expect("Keys track");
        assert_eq!(kit.midi_clips, 1);
        assert_eq!(keys.clips.len(), 1);
        let clip = &keys.clips[0];
        assert_eq!(clip.name, "In_Piano");
        assert!(clip.source.is_empty(), "a MIDI clip reads no media");
        let Rational(start, hz) = clip.start;
        assert_eq!(start / hz, 2, "the biased sample position loses its bias");
        let Rational(end, _) = clip.end;
        assert_eq!(end - start, 96_000, "the region's 2 seconds give the clip its length");
        let midi = clip.midi.as_ref().expect("the clip carries the sequence");
        assert_eq!(midi.notes.len(), 2);
        assert_eq!((midi.notes[0].start, midi.notes[0].pitch, midi.notes[0].length, midi.notes[0].velocity), (0, 62, 384, 100));
        assert_eq!(midi.notes[1].velocity, 1, "a zero velocity clamps to the model's 1");
        assert_eq!(midi.notes[1].channel, 1, "the MPE zone assigns its channel to the note it starts");
        // 2 pitch-bend points + the bank/program triple + the MPE point; the unnamed lane stays out.
        assert_eq!(midi.ctrls.len(), 6);
        assert_eq!(midi.sysex.len(), 1);
        assert_eq!(midi.sysex[0].data, "f07f");
        assert!(kit.warnings.iter().any(|w| w.contains("1 MIDI clip(s) were imported with 2 note(s), 6 controller event(s) and 1 SysEx packet(s)")));
        assert!(kit.warnings.iter().any(|w| w.contains("kind the session model does not know")), "the unnamed lane is reported");
    }

    #[test]
    fn a_midi_loop_unrolls_sharing_one_group_and_a_tick_only_placement_converts() {
        // The first placement loops twice over one iteration (960,000 source ticks = half a second);
        // the second carries only a tick position, which the session's tempo map converts.
        let doc = midi_doc(vec![vec![
            midi_placement(Some(SAMPLE_BIAS + 96_000), None, true, Some(loop_info(2, Some(960_000)))),
            midi_placement(None, Some(9_600_000), false, None),
        ]]);
        let kit = map_document(&doc, &[kick_source()], 48_000);

        let keys = kit.import_tracks.iter().find(|t| t.name == "Keys").expect("Keys track");
        assert_eq!(kit.midi_clips, 3);
        assert_eq!(keys.clips.len(), 3);
        let Rational(s0, hz) = keys.clips[0].start;
        let Rational(s1, _) = keys.clips[1].start;
        let Rational(s2, _) = keys.clips[2].start;
        let Rational(e0, _) = keys.clips[0].end;
        assert_eq!((s0 / hz, (s1 - s0) / hz), (2, 0), "the copies step by the iteration length");
        assert_eq!(e0 - s0, 24_000, "half a second at 48 kHz");
        assert!(keys.clips[0].muted && keys.clips[1].muted, "the muted placement arrives muted, on every copy");
        let Some(group) = keys.clips[0].loop_id else { panic!("the loop copies share a group id") };
        assert_eq!(keys.clips[1].loop_id, Some(group));
        assert_eq!(s2 / hz, 5, "the tick-only placement converts through the tempo map (5 seconds)");
        assert_eq!(keys.clips[2].loop_id, None);
        assert!(kit.warnings.iter().any(|w| w.contains("1 looped region(s) unrolled")), "the unrolling is reported");
        assert!(kit.warnings.iter().any(|w| w.contains("1 placement(s) arrived muted")));
    }

    #[test]
    fn an_orphan_midi_placement_and_an_endless_loop_are_reported() {
        let doc = midi_doc(vec![vec![
            MidiPlacement { region: 9, ticks: None, samples: Some(0), muted: false, loop_info: None },
            midi_placement(Some(0), None, false, Some(loop_info(u32::MAX, None))),
        ]]);
        let kit = map_document(&doc, &[kick_source()], 48_000);

        let keys = kit.import_tracks.iter().find(|t| t.name == "Keys").expect("Keys track");
        assert_eq!(kit.midi_clips, 64, "the loop unrolls at most the cap, not a stored u32::MAX");
        assert_eq!(keys.clips.len(), 64);
        assert!(kit.warnings.iter().any(|w| w.contains("name a region the session does not store")));
        assert!(kit.warnings.iter().any(|w| w.contains("more than 64 copies")));
    }
}
