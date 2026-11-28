import 'dart:async';
import 'dart:math' as math;
import 'package:flutter/cupertino.dart';
import 'package:flutter/services.dart';
import 'package:video_player/video_player.dart';
import '../core/theme/hig_colors.dart';
import '../core/theme/hig_typography.dart';
import '../core/widgets/hig_components.dart';
import '../models/pipe_models.dart';
import '../models/pipe_preferences.dart';
import '../services/pipe_api_client.dart';

enum _EditorTab { subtitle, dubbing }

enum _SubtitleOverlayStyle { yellow, apple, pop }

/// Apple HIG (iOS 18) Interactive Subtitle & Dubbing Editor.
/// Works both as Tab 1 (`Editor`) inside [HomeShell] and as a pushed screen
/// from [JobDetailScreen].
class HitlReviewScreen extends StatefulWidget {
  final JobRecord? job;
  final List<JobRecord> availableJobs;
  final PipeApiClient api;
  final PipePreferences prefs;
  final bool embeddedInTab;
  final VoidCallback? onBackToStudio;
  final ValueChanged<JobRecord>? onSelectJob;
  final VoidCallback? onJobApproved;
  final VoidCallback? onOpenCast;

  const HitlReviewScreen({
    super.key,
    required this.job,
    required this.api,
    required this.prefs,
    this.availableJobs = const [],
    this.embeddedInTab = false,
    this.onBackToStudio,
    this.onSelectJob,
    this.onJobApproved,
    this.onOpenCast,
  });

  @override
  State<HitlReviewScreen> createState() => _HitlReviewScreenState();
}

class _HitlReviewScreenState extends State<HitlReviewScreen> {
  // Editor tabs & subtitle state
  _EditorTab _tab = _EditorTab.subtitle;
  _SubtitleOverlayStyle _subStyle = _SubtitleOverlayStyle.yellow;
  bool _previewOriginalZh = false;
  bool _uncertainOnly = false;
  int _selectedCueIndex = 0;

  // Backend data
  List<SubtitleSegment> _segments = const [];
  List<EpisodeSpeaker> _episodeSpeakers = const [];
  List<CharacterRecord> _characters = const [];
  bool _loading = true;
  bool _approving = false;
  bool _remixing = false;
  String? _error;
  String? _toastMsg;
  Timer? _toastTimer;

  // Video playback state (monotonic high-precision sync, zero jump/drift)
  VideoPlayerController? _videoCtrl;
  bool _videoReady = false;
  bool _videoError = false;
  bool _isPlaying = false;
  bool _isScrubbing = false;
  Timer? _posTimer;
  DateTime? _seekGuardUntil;
  double _currentSec = 0.0;
  double _durationSec = 30.0;
  int _loadEpoch = 0;

  // Editable dubbing & render controls
  bool _enableDubbing = true;
  PipeQualityPreset _preset = PipeQualityPreset.balanced;
  String _dubbingAudioMode = 'dual';
  String _hardsubMode = 'id';
  bool _vsrClean = true;
  double _dialogueGainDb = 0.0;
  double _bgmGainDb = 2.0;
  double _duckingDb = -4.0;

  final ScrollController _subTrackScroll = ScrollController();

  @override
  void initState() {
    super.initState();
    _syncFromJob(widget.job, reloadMedia: true);
  }

  @override
  void didUpdateWidget(covariant HitlReviewScreen oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.job?.id != widget.job?.id) {
      _syncFromJob(widget.job, reloadMedia: true);
    }
  }

  @override
  void dispose() {
    _toastTimer?.cancel();
    _posTimer?.cancel();
    _subTrackScroll.dispose();
    _disposeVideoController();
    super.dispose();
  }

  void _disposeVideoController() {
    final old = _videoCtrl;
    _videoCtrl = null;
    old?.dispose();
  }

  void _syncFromJob(JobRecord? job, {required bool reloadMedia}) {
    _posTimer?.cancel();
    _isPlaying = false;
    _isScrubbing = false;
    _seekGuardUntil = null;
    _currentSec = 0.0;
    _selectedCueIndex = 0;

    if (job == null) {
      _disposeVideoController();
      _videoReady = false;
      _videoError = false;
      _segments = const [];
      _episodeSpeakers = const [];
      _loading = false;
      _error = null;
      return;
    }

    final cfg = job.config;
    _enableDubbing = job.isDracinDubbing;
    _preset = PipeQualityPresetX.fromKey(job.presetLabel);
    _dubbingAudioMode = PipePreferences.normalizeDubbingAudioMode(
      cfg['dubbing_audio_mode']?.toString() ?? widget.prefs.dubbingAudioMode,
    );
    _hardsubMode = job.hardsubMode;
    _vsrClean = job.hasVsrClean;

    final rawMix = cfg['dubbing_mix'] is Map<String, dynamic>
        ? cfg['dubbing_mix'] as Map<String, dynamic>
        : const <String, dynamic>{};
    final presetMix = _preset.profile.dubbingMix;
    _dialogueGainDb = ((rawMix['dialogue_gain_db'] as num?) ??
            presetMix['dialogue_gain_db'] ??
            0.0)
        .toDouble()
        .clamp(-6.0, 9.0);
    _bgmGainDb = ((rawMix['bgm_gain_db'] as num?) ??
            presetMix['bgm_gain_db'] ??
            0.0)
        .toDouble()
        .clamp(-12.0, 6.0);
    _duckingDb = ((rawMix['ducking_db'] as num?) ??
            presetMix['ducking_db'] ??
            -4.0)
        .toDouble()
        .clamp(-14.0, 0.0);

    _durationSec =
        (job.durationSec != null && job.durationSec! > 0) ? job.durationSec! : 30.0;

    if (reloadMedia) {
      _loadEpoch++;
      final epoch = _loadEpoch;
      _disposeVideoController();
      _videoReady = false;
      _videoError = false;
      _loadEditorData(job, epoch);
      _initVideoPlayer(job, epoch);
    }
  }

  void _showToast(String message) {
    _toastTimer?.cancel();
    if (!mounted) return;
    setState(() => _toastMsg = message);
    _toastTimer = Timer(const Duration(milliseconds: 2200), () {
      if (mounted) setState(() => _toastMsg = null);
    });
  }

  Future<void> _initVideoPlayer(JobRecord job, int epoch) async {
    final primaryUrl = job.status == 'completed'
        ? widget.api.outputVideoUrl(job.id)
        : widget.api.mediaStreamUrl(job.id);

    final ok = await _tryOpenVideo(primaryUrl, epoch);
    if (!ok && job.status == 'completed' && mounted && epoch == _loadEpoch) {
      await _tryOpenVideo(widget.api.mediaStreamUrl(job.id), epoch);
    }
  }

  Future<bool> _tryOpenVideo(String url, int epoch) async {
    VideoPlayerController? ctrl;
    try {
      ctrl = VideoPlayerController.networkUrl(Uri.parse(url));
      await ctrl.initialize().timeout(const Duration(seconds: 12));
      if (!mounted || epoch != _loadEpoch) {
        await ctrl.dispose();
        return false;
      }
      setState(() {
        _disposeVideoController();
        _videoCtrl = ctrl;
        _videoReady = true;
        _videoError = false;
        final d = ctrl!.value.duration.inMilliseconds / 1000.0;
        if (d > 0) _durationSec = d;
      });
      return true;
    } catch (_) {
      await ctrl?.dispose();
      if (mounted && epoch == _loadEpoch) {
        setState(() => _videoError = true);
      }
      return false;
    }
  }

  void _startPositionTicker() {
    _posTimer?.cancel();
    if (_videoReady && _videoCtrl != null) {
      // High-frequency 50ms poll against live ExoPlayer position (never stale
      // 500ms plugin listener) with monotonic & seek-settle guards.
      _posTimer = Timer.periodic(const Duration(milliseconds: 50), (_) async {
        final ctrl = _videoCtrl;
        if (!mounted || ctrl == null || !_isPlaying || _isScrubbing) return;
        if (_seekGuardUntil != null &&
            DateTime.now().isBefore(_seekGuardUntil!)) {
          return;
        }
        final pos = await ctrl.position;
        if (!mounted || pos == null || !_isPlaying || _isScrubbing) return;
        final posSec = (pos.inMilliseconds / 1000.0).clamp(0.0, _durationSec);

        // Detect end-of-video cleanly
        if (_durationSec > 0.5 && posSec >= _durationSec - 0.08) {
          _posTimer?.cancel();
          await ctrl.pause();
          if (mounted) {
            setState(() {
              _isPlaying = false;
              _currentSec = _durationSec;
            });
          }
          return;
        }

        // Monotonic guard: ignore tiny ExoPlayer audio-clock jitter backwards
        // (< 0.8s) that causes "00:04 -> 00:03" flicker.
        if (posSec < _currentSec && (_currentSec - posSec) < 0.8) {
          return;
        }

        if ((posSec - _currentSec).abs() >= 0.04) {
          final nextIdx = _findCueIndexAt(posSec);
          setState(() {
            _currentSec = posSec;
            if (nextIdx != -1) _selectedCueIndex = nextIdx;
          });
        }
      });
    } else {
      // Smooth fallback preview ticker when network video stream isn't ready
      _posTimer = Timer.periodic(const Duration(milliseconds: 50), (_) {
        if (!mounted || !_isPlaying || _isScrubbing) return;
        final next = _currentSec + 0.05;
        final wrapped = next >= _durationSec ? 0.0 : next;
        final nextIdx = _findCueIndexAt(wrapped);
        setState(() {
          _currentSec = wrapped;
          if (nextIdx != -1) _selectedCueIndex = nextIdx;
        });
      });
    }
  }

  Future<void> _togglePlay() async {
    HapticFeedback.selectionClick();
    if (_isPlaying) {
      // Stop ticker FIRST and lock displayed timestamp so pausing at 00:04
      // never jumps forward to 00:05.
      _posTimer?.cancel();
      final lockedSec = _currentSec;
      setState(() {
        _isPlaying = false;
        _currentSec = lockedSec;
      });
      if (_videoReady && _videoCtrl != null) {
        await _videoCtrl!.pause();
      }
      return;
    }

    // Starting playback
    if (_videoReady && _videoCtrl != null) {
      if (_currentSec >= _durationSec - 0.1) {
        _currentSec = 0.0;
        await _videoCtrl!.seekTo(Duration.zero);
      }
      _seekGuardUntil = DateTime.now().add(const Duration(milliseconds: 220));
      setState(() => _isPlaying = true);
      await _videoCtrl!.play();
      _startPositionTicker();
    } else {
      setState(() => _isPlaying = true);
      _startPositionTicker();
    }
  }

  Future<void> _commitSeek(double sec) async {
    final clamped = sec.clamp(0.0, _durationSec);
    final nextIdx = _findCueIndexAt(clamped);
    _seekGuardUntil = DateTime.now().add(const Duration(milliseconds: 380));
    setState(() {
      _currentSec = clamped;
      if (nextIdx != -1) _selectedCueIndex = nextIdx;
    });
    if (_videoReady && _videoCtrl != null) {
      await _videoCtrl!.seekTo(Duration(milliseconds: (clamped * 1000).round()));
    }
  }

  int _findCueIndexAt(double sec) {
    final ms = (sec * 1000).round();
    for (int i = 0; i < _segments.length; i++) {
      if (ms >= _segments[i].startMs && ms <= _segments[i].endMs) {
        return i;
      }
    }
    return -1;
  }

  Future<void> _loadEditorData(JobRecord job, int epoch) async {
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final segs = await widget.api.getJobSegments(job.id);
      JobDiarizationData? diar;
      try {
        diar = await widget.api.getJobDiarization(job.id);
      } catch (_) {}

      if (!mounted || epoch != _loadEpoch) return;
      double maxSegSec = _durationSec;
      for (final s in segs) {
        final end = s.endMs / 1000.0;
        if (end > maxSegSec) maxSegSec = end;
      }

      setState(() {
        _segments = segs;
        if (diar != null) {
          _episodeSpeakers = diar.episodeSpeakers;
          _characters = diar.characters;
        }
        if (!_videoReady && maxSegSec > 0) {
          _durationSec = maxSegSec;
        }
        _loading = false;
      });
    } catch (e) {
      if (!mounted || epoch != _loadEpoch) return;
      setState(() {
        _error = e.toString();
        _loading = false;
      });
    }
  }

  SubtitleSegment? get _activeSegment {
    if (_segments.isEmpty) return null;
    final idx = _findCueIndexAt(_currentSec);
    if (idx != -1) return _segments[idx];
    final safeIdx = _selectedCueIndex.clamp(0, _segments.length - 1);
    return _segments[safeIdx];
  }

  String _fmtSec(double sec) {
    final total = math.max(0, sec.floor());
    final m = (total ~/ 60).toString().padLeft(2, '0');
    final s = (total % 60).toString().padLeft(2, '0');
    return '$m:$s';
  }

  void _applyQualityPreset(PipeQualityPreset next) {
    final mix = next.profile.dubbingMix;
    setState(() {
      _preset = next;
      _dialogueGainDb = (mix['dialogue_gain_db'] ?? 0.0).clamp(-6.0, 9.0);
      _bgmGainDb = (mix['bgm_gain_db'] ?? 0.0).clamp(-12.0, 6.0);
      _duckingDb = (mix['ducking_db'] ?? -4.0).clamp(-14.0, 0.0);
    });
    _showToast('${next.label} preset applied');
  }

  Future<void> _selectCueByIndex(int idx) async {
    if (idx < 0 || idx >= _segments.length) return;
    HapticFeedback.selectionClick();
    setState(() => _selectedCueIndex = idx);
    await _commitSeek(_segments[idx].startMs / 1000.0 + 0.05);
  }

  Future<void> _openJobPickerSheet() async {
    final jobs = widget.availableJobs;
    if (jobs.isEmpty) return;
    HapticFeedback.selectionClick();
    final picked = await showCupertinoModalPopup<JobRecord>(
      context: context,
      builder: (ctx) => CupertinoActionSheet(
        title: const Text('Switch Video Project'),
        actions: [
          for (final j in jobs.take(12))
            CupertinoActionSheetAction(
              isDefaultAction: j.id == widget.job?.id,
              onPressed: () => Navigator.of(ctx).pop(j),
              child: Text(
                '${j.cleanTitle} (${j.statusLabel})',
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
              ),
            ),
        ],
        cancelButton: CupertinoActionSheetAction(
          onPressed: () => Navigator.of(ctx).pop(),
          child: const Text('Cancel'),
        ),
      ),
    );
    if (picked != null && picked.id != widget.job?.id) {
      widget.onSelectJob?.call(picked);
    }
  }

  Future<void> _editSegmentSheet(SubtitleSegment seg, int listIdx) async {
    final job = widget.job;
    if (job == null) return;
    await _commitSeek(seg.startMs / 1000.0 + 0.05);
    if (!mounted) return;
    setState(() => _selectedCueIndex = listIdx);

    final ctrl = TextEditingController(text: seg.idText);
    final saved = await showHigBottomSheet<String>(
      context: context,
      maxHeightFraction: 0.65,
      builder: (ctx) {
        final sheetCard = HigColors.resolve(HigColors.sheetCard, ctx);
        final secCol = HigColors.resolve(HigColors.secondaryLabel, ctx);
        final labelCol = HigColors.resolve(HigColors.label, ctx);

        return Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            HigSheetHeader(
              title: 'Edit Line #${seg.seqIndex + 1}',
              subtitle:
                  '${seg.timeRangeLabel}${seg.speaker != null ? ' · ${seg.speaker}' : ''}',
              closeLabel: 'Cancel',
            ),
            Flexible(
              child: SingleChildScrollView(
                padding: const EdgeInsets.fromLTRB(16, 14, 16, 22),
                child: SafeArea(
                  top: false,
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      if (seg.zhText.trim().isNotEmpty) ...[
                        Text(
                          'ORIGINAL SOURCE',
                          style: HigTypography.caption2(
                            ctx,
                            color: secCol,
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                        const SizedBox(height: 4),
                        HigInsetCard(
                          backgroundColor: sheetCard,
                          radius: 12,
                          padding: const EdgeInsets.all(11),
                          child: SizedBox(
                            width: double.infinity,
                            child: Text(
                              seg.zhText,
                              style: HigTypography.footnote(
                                ctx,
                                color: labelCol,
                              ),
                            ),
                          ),
                        ),
                        const SizedBox(height: 12),
                      ],
                      Text(
                        'TRANSLATED SUBTITLE',
                        style: HigTypography.caption2(
                          ctx,
                          color: secCol,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                      const SizedBox(height: 6),
                      CupertinoTextField(
                        controller: ctrl,
                        maxLines: 4,
                        minLines: 2,
                        autofocus: true,
                        padding: const EdgeInsets.all(12),
                        decoration: BoxDecoration(
                          color: sheetCard,
                          borderRadius: BorderRadius.circular(12),
                          border: Border.all(
                            color: HigColors.resolve(HigColors.separator, ctx)
                                .withValues(alpha: 0.55),
                            width: 0.5,
                          ),
                        ),
                      ),
                      const SizedBox(height: 14),
                      HigPrimaryButton(
                        label: 'Save Subtitle Line',
                        icon: CupertinoIcons.checkmark_alt,
                        onPressed: () => Navigator.of(ctx).pop(ctrl.text.trim()),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ],
        );
      },
    );

    ctrl.dispose();
    if (saved == null || saved == seg.idText) return;
    try {
      await widget.api.patchSegmentText(
        job.id,
        seqIndex: seg.seqIndex,
        idText: saved,
      );
      HapticFeedback.lightImpact();
      if (!mounted) return;
      setState(() {
        _segments = _segments
            .map((s) => s.seqIndex == seg.seqIndex
                ? s.copyWith(idText: saved, edited: true)
                : s)
            .toList();
      });
      _showToast('Line #${seg.seqIndex + 1} saved');
    } catch (e) {
      if (!mounted) return;
      _showErrorDialog('Could not save subtitle', e.toString());
    }
  }

  Future<void> _pickCharacterForSpeaker(EpisodeSpeaker sp) async {
    final job = widget.job;
    if (job == null) return;
    HapticFeedback.selectionClick();
    final selected = await showCupertinoModalPopup<String>(
      context: context,
      builder: (ctx) => CupertinoActionSheet(
        title: Text('Assign Cast Voice for ${sp.speakerId}'),
        message: Text(
          _characters.isEmpty
              ? 'No Cast characters saved yet. Add profiles in Account -> Voice Cast.'
              : 'Pick a Cast voice profile to bind to this speaker.',
        ),
        actions: [
          for (final ch in _characters)
            CupertinoActionSheetAction(
              isDefaultAction: ch.id == sp.characterId,
              onPressed: () => Navigator.of(ctx).pop(ch.id),
              child: Text(
                '${ch.displayName}${ch.speakingStyle.isNotEmpty ? ' · ${ch.speakingStyle}' : ''}',
              ),
            ),
        ],
        cancelButton: CupertinoActionSheetAction(
          onPressed: () => Navigator.of(ctx).pop(),
          child: const Text('Cancel'),
        ),
      ),
    );
    if (selected == null || selected == sp.characterId) return;
    try {
      await widget.api.assignEpisodeSpeaker(
        job.id,
        speakerId: sp.speakerId,
        characterId: selected,
      );
      HapticFeedback.lightImpact();
      await _loadEditorData(job, _loadEpoch);
      _showToast('Voice assigned to ${sp.speakerId}');
    } catch (e) {
      if (!mounted) return;
      _showErrorDialog('Speaker assignment failed', e.toString());
    }
  }

  Future<void> _runAudioRemix() async {
    final job = widget.job;
    if (job == null || _remixing) return;
    HapticFeedback.mediumImpact();
    setState(() => _remixing = true);
    try {
      await widget.api.remixDubbingAudio(
        job.id,
        dialogueGainDb: _dialogueGainDb,
        bgmGainDb: _bgmGainDb,
        duckingDb: _duckingDb,
      );
      if (!mounted) return;
      HapticFeedback.lightImpact();
      setState(() => _remixing = false);
      _showToast('Audio mix updated on PC');
    } catch (e) {
      if (!mounted) return;
      setState(() => _remixing = false);
      _showErrorDialog('Audio remix failed', e.toString());
    }
  }

  Future<void> _confirmApproveAndRender() async {
    final job = widget.job;
    if (job == null || _approving) return;
    HapticFeedback.mediumImpact();
    setState(() => _approving = true);
    try {
      await widget.api.approveJob(
        job.id,
        hardsubMode: _hardsubMode,
        removeWatermark: _vsrClean,
        removeHardsubs: _vsrClean,
        enableDubbing: _enableDubbing,
        ttsModel: _enableDubbing ? _preset.profile.ttsModel : null,
        dubbingAudioMode: _enableDubbing ? _dubbingAudioMode : null,
        dubbingMix: _enableDubbing
            ? {
                'dialogue_gain_db': _dialogueGainDb,
                'bgm_gain_db': _bgmGainDb,
                'ducking_db': _duckingDb,
              }
            : null,
      );
      HapticFeedback.heavyImpact();
      if (!mounted) return;
      setState(() => _approving = false);
      if (widget.embeddedInTab) {
        widget.onJobApproved?.call();
        _showToast('Render started on PC GPU');
      } else {
        Navigator.of(context).pop(true);
      }
    } catch (e) {
      if (!mounted) return;
      setState(() => _approving = false);
      _showErrorDialog('Render failed to start', e.toString());
    }
  }

  Future<void> _openLogsAndTimelineSheet() async {
    final job = widget.job;
    if (job == null) return;
    List<JobLogEntry> logs = const [];
    JobRecord latestJob = job;
    try {
      final res = await Future.wait([
        widget.api.getJob(job.id),
        widget.api.getJobLogs(job.id, limit: 80),
      ]);
      latestJob = res[0] as JobRecord;
      logs = (res[1] as List<JobLogEntry>).reversed.toList();
    } catch (_) {}

    if (!mounted) return;
    await showHigBottomSheet<void>(
      context: context,
      maxHeightFraction: 0.82,
      builder: (ctx) => _PipelineLogsSheet(job: latestJob, logs: logs),
    );
  }

  void _showErrorDialog(String title, String message) {
    showCupertinoDialog<void>(
      context: context,
      builder: (ctx) => CupertinoAlertDialog(
        title: Text(title),
        content: Text(message),
        actions: [
          CupertinoDialogAction(
            onPressed: () => Navigator.of(ctx).pop(),
            child: const Text('OK'),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final bg = HigColors.resolve(HigColors.groupedBackground, context);
    final labelCol = HigColors.resolve(HigColors.label, context);
    final secCol = HigColors.resolve(HigColors.secondaryLabel, context);
    final blue = HigColors.resolve(HigColors.blue, context);
    final blueTint = HigColors.resolve(HigColors.blueTint, context);
    final indigo = HigColors.resolve(HigColors.indigo, context);
    final indigoTint = HigColors.resolve(HigColors.indigoTint, context);

    final job = widget.job;
    if (job == null) {
      return CupertinoPageScaffold(
        backgroundColor: bg,
        navigationBar: CupertinoNavigationBar(
          backgroundColor: HigColors.resolve(HigColors.glassBar, context),
          middle: const Text('Editor'),
        ),
        child: Center(
          child: Padding(
            padding: const EdgeInsets.all(28),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                Container(
                  width: 58,
                  height: 58,
                  decoration: BoxDecoration(
                    color: blueTint,
                    borderRadius: BorderRadius.circular(18),
                  ),
                  child: Icon(
                    CupertinoIcons.captions_bubble_fill,
                    size: 28,
                    color: blue,
                  ),
                ),
                const SizedBox(height: 14),
                Text(
                  'No Video Selected',
                  style: HigTypography.title3(context, color: labelCol),
                ),
                const SizedBox(height: 6),
                Text(
                  'Pick a video or tap Edit Video on any project in Studio to open the live subtitle & dubbing editor.',
                  textAlign: TextAlign.center,
                  style: HigTypography.footnote(context, color: secCol),
                ),
                if (widget.onBackToStudio != null) ...[
                  const SizedBox(height: 18),
                  SizedBox(
                    width: 180,
                    child: HigPrimaryButton(
                      label: 'Go to Studio',
                      onPressed: widget.onBackToStudio,
                    ),
                  ),
                ],
              ],
            ),
          ),
        ),
      );
    }

    final activeSeg = _activeSegment;
    final overlayText = activeSeg == null
        ? ''
        : (_previewOriginalZh ? activeSeg.zhText : activeSeg.idText);

    final uncertainCount = _segments.where((s) => s.isUncertain).length;
    final visibleSegments = _uncertainOnly
        ? _segments.where((s) => s.isUncertain).toList()
        : _segments;

    final isRerender = job.status == 'completed';

    return CupertinoPageScaffold(
      backgroundColor: bg,
      navigationBar: CupertinoNavigationBar(
        backgroundColor: HigColors.resolve(HigColors.glassBar, context),
        leading: widget.embeddedInTab && widget.onBackToStudio != null
            ? CupertinoButton(
                padding: EdgeInsets.zero,
                onPressed: () {
                  HapticFeedback.selectionClick();
                  widget.onBackToStudio!();
                },
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Icon(CupertinoIcons.back, size: 20, color: blue),
                    Text(
                      'Studio',
                      style: TextStyle(fontSize: 15, color: blue),
                    ),
                  ],
                ),
              )
            : null,
        middle: GestureDetector(
          onTap: widget.availableJobs.length > 1 ? _openJobPickerSheet : null,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Flexible(
                    child: Text(
                      job.cleanTitle,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        fontSize: 14,
                        fontWeight: FontWeight.w600,
                        color: labelCol,
                      ),
                    ),
                  ),
                  if (widget.availableJobs.length > 1) ...[
                    const SizedBox(width: 3),
                    Icon(
                      CupertinoIcons.chevron_down,
                      size: 12,
                      color: secCol,
                    ),
                  ],
                ],
              ),
              const SizedBox(height: 1),
              Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Container(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 5,
                      vertical: 1,
                    ),
                    decoration: BoxDecoration(
                      color: _enableDubbing ? indigoTint : blueTint,
                      borderRadius: BorderRadius.circular(4),
                    ),
                    child: Text(
                      _enableDubbing ? 'DUB' : 'SUBS',
                      style: TextStyle(
                        fontSize: 9.5,
                        fontWeight: FontWeight.w700,
                        color: _enableDubbing ? indigo : blue,
                      ),
                    ),
                  ),
                  const SizedBox(width: 4),
                  Container(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 5,
                      vertical: 1,
                    ),
                    decoration: BoxDecoration(
                      color: blueTint,
                      borderRadius: BorderRadius.circular(4),
                    ),
                    child: Text(
                      _preset.label,
                      style: TextStyle(
                        fontSize: 9.5,
                        fontWeight: FontWeight.w700,
                        color: blue,
                      ),
                    ),
                  ),
                ],
              ),
            ],
          ),
        ),
        trailing: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            CupertinoButton(
              padding: const EdgeInsets.symmetric(horizontal: 5),
              minimumSize: const Size(32, 32),
              onPressed: _openLogsAndTimelineSheet,
              child: Icon(
                CupertinoIcons.doc_text_search,
                size: 19,
                color: blue,
              ),
            ),
            HigTapScale(
              onTap: _approving ? null : _confirmApproveAndRender,
              child: Container(
                padding: const EdgeInsets.symmetric(
                  horizontal: 11,
                  vertical: 5,
                ),
                decoration: BoxDecoration(
                  color: blue,
                  borderRadius: BorderRadius.circular(999),
                ),
                child: _approving
                    ? const CupertinoActivityIndicator(
                        radius: 7,
                        color: CupertinoColors.white,
                      )
                    : Text(
                        isRerender ? 'Export' : 'Approve',
                        style: const TextStyle(
                          fontSize: 12.5,
                          fontWeight: FontWeight.w600,
                          color: CupertinoColors.white,
                        ),
                      ),
              ),
            ),
          ],
        ),
      ),
      child: Stack(
        children: [
          SafeArea(
            bottom: false,
            child: ListView(
              physics: const BouncingScrollPhysics(),
              padding: EdgeInsets.fromLTRB(
                16,
                12,
                16,
                widget.embeddedInTab ? 114 : 32,
              ),
              children: [
                // 1. Video Preview Stage + Synchronized Live Subtitle Overlay
                _VideoPreviewStage(
                  controller: _videoCtrl,
                  videoReady: _videoReady,
                  videoError: _videoError,
                  thumbnailUrl: widget.api.thumbnailUrl(job.id),
                  isPlaying: _isPlaying,
                  timeDisplay:
                      '${_fmtSec(_currentSec)} / ${_fmtSec(_durationSec)}',
                  overlayText: overlayText,
                  overlayStyle: _subStyle,
                  onTogglePlay: _togglePlay,
                ),

                // 2. Smooth Transport & Scrubber Row (no drag-seek jitter!)
                const SizedBox(height: 10),
                Row(
                  children: [
                    HigTapScale(
                      onTap: _togglePlay,
                      child: Container(
                        width: 34,
                        height: 34,
                        decoration: BoxDecoration(
                          color: blueTint,
                          shape: BoxShape.circle,
                        ),
                        child: Icon(
                          _isPlaying
                              ? CupertinoIcons.pause_fill
                              : CupertinoIcons.play_fill,
                          size: 15,
                          color: blue,
                        ),
                      ),
                    ),
                    const SizedBox(width: 8),
                    Expanded(
                      child: CupertinoSlider(
                        value: _currentSec.clamp(0.0, math.max(1.0, _durationSec)),
                        min: 0.0,
                        max: math.max(1.0, _durationSec),
                        activeColor: blue,
                        onChangeStart: (_) {
                          _isScrubbing = true;
                        },
                        onChanged: (val) {
                          final idx = _findCueIndexAt(val);
                          setState(() {
                            _currentSec = val;
                            if (idx != -1) _selectedCueIndex = idx;
                          });
                        },
                        onChangeEnd: (val) async {
                          _isScrubbing = false;
                          await _commitSeek(val);
                        },
                      ),
                    ),
                    const SizedBox(width: 6),
                    SizedBox(
                      width: 44,
                      child: Text(
                        _fmtSec(_currentSec),
                        textAlign: TextAlign.right,
                        style: HigTypography.caption(
                          context,
                          color: secCol,
                          fontWeight: FontWeight.w600,
                          tabular: true,
                        ),
                      ),
                    ),
                  ],
                ),

                // 3. Reference-Matched Multi-Track Timeline (SUB text pills + DUB waveform)
                const SizedBox(height: 8),
                _ReferenceTimelineTracks(
                  segments: _segments,
                  selectedCueIndex: _selectedCueIndex,
                  durationSec: _durationSec,
                  currentSec: _currentSec,
                  dubbingEnabled: _enableDubbing,
                  dubGainDb: _dialogueGainDb,
                  previewOriginalZh: _previewOriginalZh,
                  scrollController: _subTrackScroll,
                  onSelectCue: _selectCueByIndex,
                  onSeekSec: _commitSeek,
                ),

                // 4. Segmented Control: Subtitle | Adjust Dubbing
                const SizedBox(height: 14),
                HigSegmentedControl<_EditorTab>(
                  groupValue: _tab,
                  onValueChanged: (next) => setState(() => _tab = next),
                  children: const {
                    _EditorTab.subtitle: Padding(
                      padding: EdgeInsets.symmetric(vertical: 7),
                      child: Text(
                        'Subtitle',
                        style: TextStyle(
                          fontSize: 13.5,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ),
                    _EditorTab.dubbing: Padding(
                      padding: EdgeInsets.symmetric(vertical: 7),
                      child: Text(
                        'Adjust Dubbing',
                        style: TextStyle(
                          fontSize: 13.5,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ),
                  },
                ),
                const SizedBox(height: 14),

                // 5. Active Tab Panel
                if (_tab == _EditorTab.subtitle)
                  _buildSubtitlePanel(
                    context,
                    visibleSegments: visibleSegments,
                    activeSeg: activeSeg,
                    uncertainCount: uncertainCount,
                    blue: blue,
                    blueTint: blueTint,
                    secCol: secCol,
                    labelCol: labelCol,
                  )
                else
                  _buildDubbingPanel(
                    context,
                    blue: blue,
                    indigo: indigo,
                    indigoTint: indigoTint,
                    secCol: secCol,
                    labelCol: labelCol,
                  ),

                const SizedBox(height: 16),
                HigPrimaryButton(
                  label: isRerender
                      ? 'Save & Re-render Video'
                      : 'Approve & Start Render',
                  icon: CupertinoIcons.sparkles,
                  loading: _approving,
                  onPressed: _approving ? null : _confirmApproveAndRender,
                ),
              ],
            ),
          ),

          // Floating Toast
          if (_toastMsg != null)
            Positioned(
              top: MediaQuery.of(context).padding.top + 54,
              left: 20,
              right: 20,
              child: Center(child: HigToastBanner(message: _toastMsg!)),
            ),
        ],
      ),
    );
  }

  Widget _buildSubtitlePanel(
    BuildContext context, {
    required List<SubtitleSegment> visibleSegments,
    required SubtitleSegment? activeSeg,
    required int uncertainCount,
    required Color blue,
    required Color blueTint,
    required Color secCol,
    required Color labelCol,
  }) {
    final orange = HigColors.resolve(HigColors.orange, context);
    final orangeTint = HigColors.resolve(HigColors.orangeTint, context);
    final green = HigColors.resolve(HigColors.green, context);
    final fillQuat = HigColors.resolve(HigColors.fillQuaternary, context);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        HigInsetCard(
          radius: 14,
          padding: const EdgeInsets.all(12),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  Text(
                    'SUBTITLE STYLE',
                    style: HigTypography.caption2(
                      context,
                      color: secCol,
                      fontWeight: FontWeight.w600,
                    ).copyWith(letterSpacing: 0.4),
                  ),
                  const Spacer(),
                  Text(
                    'Preview ZH',
                    style: HigTypography.caption(context, color: secCol),
                  ),
                  const SizedBox(width: 6),
                  Transform.scale(
                    scale: 0.8,
                    child: CupertinoSwitch(
                      value: _previewOriginalZh,
                      activeTrackColor: green,
                      onChanged: (v) {
                        HapticFeedback.selectionClick();
                        setState(() => _previewOriginalZh = v);
                      },
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 8),
              Row(
                children: [
                  _StyleChoicePill(
                    label: 'Yellow Box',
                    selected: _subStyle == _SubtitleOverlayStyle.yellow,
                    onTap: () =>
                        setState(() => _subStyle = _SubtitleOverlayStyle.yellow),
                  ),
                  const SizedBox(width: 8),
                  _StyleChoicePill(
                    label: 'Apple Clean',
                    selected: _subStyle == _SubtitleOverlayStyle.apple,
                    onTap: () =>
                        setState(() => _subStyle = _SubtitleOverlayStyle.apple),
                  ),
                  const SizedBox(width: 8),
                  _StyleChoicePill(
                    label: 'Bold Pop',
                    selected: _subStyle == _SubtitleOverlayStyle.pop,
                    onTap: () =>
                        setState(() => _subStyle = _SubtitleOverlayStyle.pop),
                  ),
                ],
              ),
            ],
          ),
        ),
        const SizedBox(height: 12),

        Row(
          children: [
            Text(
              'SUBTITLE LINES (${_segments.length})',
              style: HigTypography.caption(
                context,
                color: secCol,
                fontWeight: FontWeight.w600,
                tabular: true,
              ).copyWith(letterSpacing: 0.4),
            ),
            const Spacer(),
            if (uncertainCount > 0)
              HigTapScale(
                onTap: () => setState(() => _uncertainOnly = !_uncertainOnly),
                child: HigPillBadge(
                  label: _uncertainOnly
                      ? 'Showing Uncertain ($uncertainCount)'
                      : 'Uncertain ($uncertainCount)',
                  foreground: _uncertainOnly ? CupertinoColors.white : orange,
                  background: _uncertainOnly ? orange : orangeTint,
                  fontSize: 11,
                ),
              ),
          ],
        ),
        const SizedBox(height: 10),

        if (_loading)
          const Padding(
            padding: EdgeInsets.symmetric(vertical: 36),
            child: Center(child: CupertinoActivityIndicator(radius: 13)),
          )
        else if (_error != null)
          HigInsetCard(
            padding: const EdgeInsets.all(16),
            child: Text(_error!, style: HigTypography.footnote(context)),
          )
        else if (visibleSegments.isEmpty)
          HigInsetCard(
            padding: const EdgeInsets.symmetric(vertical: 28, horizontal: 16),
            child: Center(
              child: Text(
                _uncertainOnly
                    ? 'No uncertain lines in this job.'
                    : 'No subtitle segments available yet.',
                style: HigTypography.footnote(context, color: secCol),
              ),
            ),
          )
        else
          for (int i = 0; i < visibleSegments.length; i++) ...[
            Builder(
              builder: (ctx) {
                final seg = visibleSegments[i];
                final isCurrent = activeSeg?.seqIndex == seg.seqIndex;
                return HigTapScale(
                  onTap: () => _editSegmentSheet(seg, i),
                  pressedScale: 0.985,
                  child: HigInsetCard(
                    radius: 14,
                    borderColor: isCurrent ? blue : null,
                    borderWidth: isCurrent ? 1.4 : 0.5,
                    padding: const EdgeInsets.all(12),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Row(
                          children: [
                            HigTapScale(
                              onTap: () =>
                                  _commitSeek(seg.startMs / 1000.0 + 0.05),
                              child: Container(
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 7,
                                  vertical: 3,
                                ),
                                decoration: BoxDecoration(
                                  color: isCurrent ? blueTint : fillQuat,
                                  borderRadius: BorderRadius.circular(6),
                                ),
                                child: Text(
                                  '#${seg.seqIndex + 1} · ${seg.timeRangeLabel}',
                                  style: HigTypography.caption2(
                                    context,
                                    color: isCurrent ? blue : secCol,
                                    fontWeight: FontWeight.w700,
                                    tabular: true,
                                  ),
                                ),
                              ),
                            ),
                            if (seg.speaker != null &&
                                seg.speaker!.isNotEmpty) ...[
                              const SizedBox(width: 6),
                              Text(
                                seg.speaker!,
                                style: HigTypography.caption2(
                                  context,
                                  color: HigColors.resolve(
                                    HigColors.indigo,
                                    context,
                                  ),
                                  fontWeight: FontWeight.w600,
                                ),
                              ),
                            ],
                            const Spacer(),
                            if (seg.isUncertain)
                              HigPillBadge(
                                label: 'Uncertain',
                                foreground: orange,
                                background: orangeTint,
                                fontSize: 10,
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 7,
                                  vertical: 2.5,
                                ),
                              ),
                            if (seg.edited) ...[
                              const SizedBox(width: 5),
                              HigPillBadge(
                                label: 'Edited',
                                foreground: blue,
                                background: blueTint,
                                fontSize: 10,
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 7,
                                  vertical: 2.5,
                                ),
                              ),
                            ],
                          ],
                        ),
                        if (seg.zhText.trim().isNotEmpty) ...[
                          const SizedBox(height: 6),
                          Text(
                            seg.zhText,
                            style: HigTypography.caption(context, color: secCol),
                          ),
                        ],
                        const SizedBox(height: 4),
                        Text(
                          seg.idText,
                          style: HigTypography.subhead(
                            context,
                            color: labelCol,
                            fontWeight: FontWeight.w500,
                          ),
                        ),
                      ],
                    ),
                  ),
                );
              },
            ),
            const SizedBox(height: 8),
          ],
      ],
    );
  }

  Widget _buildDubbingPanel(
    BuildContext context, {
    required Color blue,
    required Color indigo,
    required Color indigoTint,
    required Color secCol,
    required Color labelCol,
  }) {
    final green = HigColors.resolve(HigColors.green, context);
    final fillQuat = HigColors.resolve(HigColors.fillQuaternary, context);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        HigInsetCard(
          radius: 14,
          padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 11),
          child: Row(
            children: [
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      'Enable AI Dubbing',
                      style: HigTypography.subhead(
                        context,
                        color: labelCol,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                    Text(
                      'Turn off to export translated subtitles only',
                      style: HigTypography.caption(context, color: secCol),
                    ),
                  ],
                ),
              ),
              CupertinoSwitch(
                value: _enableDubbing,
                activeTrackColor: indigo,
                onChanged: (v) {
                  HapticFeedback.selectionClick();
                  setState(() => _enableDubbing = v);
                },
              ),
            ],
          ),
        ),
        const SizedBox(height: 12),

        HigInsetCard(
          radius: 14,
          padding: const EdgeInsets.all(14),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  Text(
                    'QUALITY PRESET',
                    style: HigTypography.caption2(
                      context,
                      color: secCol,
                      fontWeight: FontWeight.w600,
                    ).copyWith(letterSpacing: 0.4),
                  ),
                  const Spacer(),
                  Text(
                    _preset.profile.ttsModel == 'qwen3-tts-0.6b'
                        ? 'Qwen3 0.6B'
                        : 'Qwen3 1.7B Acting',
                    style: HigTypography.caption(
                      context,
                      color: blue,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 10),
              HigSegmentedControl<PipeQualityPreset>(
                groupValue: _preset,
                onValueChanged: _applyQualityPreset,
                children: const {
                  PipeQualityPreset.studio: Padding(
                    padding: EdgeInsets.symmetric(vertical: 6),
                    child: Text(
                      'Studio',
                      style: TextStyle(fontSize: 13, fontWeight: FontWeight.w600),
                    ),
                  ),
                  PipeQualityPreset.balanced: Padding(
                    padding: EdgeInsets.symmetric(vertical: 6),
                    child: Text(
                      'Balance',
                      style: TextStyle(fontSize: 13, fontWeight: FontWeight.w600),
                    ),
                  ),
                  PipeQualityPreset.low: Padding(
                    padding: EdgeInsets.symmetric(vertical: 6),
                    child: Text(
                      'Low',
                      style: TextStyle(fontSize: 13, fontWeight: FontWeight.w600),
                    ),
                  ),
                },
              ),
            ],
          ),
        ),
        const SizedBox(height: 12),

        HigInsetCard(
          radius: 14,
          padding: const EdgeInsets.all(14),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  Text(
                    'CAST VOICES',
                    style: HigTypography.caption2(
                      context,
                      color: secCol,
                      fontWeight: FontWeight.w600,
                    ).copyWith(letterSpacing: 0.4),
                  ),
                  const Spacer(),
                  if (widget.onOpenCast != null)
                    HigTapScale(
                      onTap: widget.onOpenCast,
                      child: Text(
                        'Manage Cast (${_characters.length})',
                        style: HigTypography.caption(
                          context,
                          color: blue,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    )
                  else
                    Text(
                      '${_characters.length} in Cast',
                      style: HigTypography.caption(context, color: secCol),
                    ),
                ],
              ),
              const SizedBox(height: 10),
              if (_episodeSpeakers.isEmpty)
                Text(
                  _characters.isEmpty
                      ? 'Auto voice assignment active. Add named voice profiles in Voice Cast.'
                      : 'Speakers auto-match against your ${_characters.length} Cast voice profiles.',
                  style: HigTypography.footnote(context, color: secCol),
                )
              else
                Column(
                  children: [
                    for (int i = 0; i < _episodeSpeakers.length; i++) ...[
                      if (i > 0) const HigSeparator(),
                      HigTapScale(
                        onTap: () =>
                            _pickCharacterForSpeaker(_episodeSpeakers[i]),
                        child: Padding(
                          padding: const EdgeInsets.symmetric(vertical: 9),
                          child: Row(
                            children: [
                              Container(
                                width: 32,
                                height: 32,
                                alignment: Alignment.center,
                                decoration: BoxDecoration(
                                  color: indigoTint,
                                  borderRadius: BorderRadius.circular(10),
                                ),
                                child: Icon(
                                  CupertinoIcons.person_fill,
                                  size: 16,
                                  color: indigo,
                                ),
                              ),
                              const SizedBox(width: 10),
                              Expanded(
                                child: Column(
                                  crossAxisAlignment: CrossAxisAlignment.start,
                                  children: [
                                    Text(
                                      _episodeSpeakers[i].characterName ??
                                          _episodeSpeakers[i].speakerId,
                                      style: HigTypography.subhead(
                                        context,
                                        color: labelCol,
                                        fontWeight: FontWeight.w600,
                                      ),
                                    ),
                                    Text(
                                      _episodeSpeakers[i].characterName != null
                                          ? '${_episodeSpeakers[i].speakerId} · Assigned'
                                          : 'Tap to assign Cast voice',
                                      style: HigTypography.caption(
                                        context,
                                        color: secCol,
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                              Icon(
                                CupertinoIcons.chevron_right,
                                size: 15,
                                color: HigColors.resolve(
                                  HigColors.tertiaryLabel,
                                  context,
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                    ],
                  ],
                ),
            ],
          ),
        ),
        const SizedBox(height: 12),

        HigInsetCard(
          radius: 14,
          padding: const EdgeInsets.all(14),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                'AUDIO TRACK & MIX',
                style: HigTypography.caption2(
                  context,
                  color: secCol,
                  fontWeight: FontWeight.w600,
                ).copyWith(letterSpacing: 0.4),
              ),
              const SizedBox(height: 10),
              HigSegmentedControl<String>(
                groupValue: _dubbingAudioMode,
                onValueChanged: (v) => setState(() => _dubbingAudioMode = v),
                children: const {
                  'dual': Padding(
                    padding: EdgeInsets.symmetric(vertical: 6),
                    child: Text(
                      'Dual Track',
                      style:
                          TextStyle(fontSize: 12.5, fontWeight: FontWeight.w600),
                    ),
                  ),
                  'replace': Padding(
                    padding: EdgeInsets.symmetric(vertical: 6),
                    child: Text(
                      'Replace',
                      style:
                          TextStyle(fontSize: 12.5, fontWeight: FontWeight.w600),
                    ),
                  ),
                  'export_only': Padding(
                    padding: EdgeInsets.symmetric(vertical: 6),
                    child: Text(
                      'WAV Only',
                      style:
                          TextStyle(fontSize: 12.5, fontWeight: FontWeight.w600),
                    ),
                  ),
                },
              ),
              const SizedBox(height: 14),
              _MixSliderRow(
                label: 'Dub Dialogue Gain',
                valueLabel:
                    '${_dialogueGainDb >= 0 ? '+' : ''}${_dialogueGainDb.toStringAsFixed(1)} dB',
                value: _dialogueGainDb,
                min: -6.0,
                max: 9.0,
                activeColor: blue,
                onChanged: (v) => setState(() => _dialogueGainDb = v),
              ),
              const Padding(
                padding: EdgeInsets.symmetric(vertical: 8),
                child: HigSeparator(),
              ),
              _MixSliderRow(
                label: 'Original BGM & SFX Bed',
                valueLabel:
                    '${_bgmGainDb >= 0 ? '+' : ''}${_bgmGainDb.toStringAsFixed(1)} dB',
                value: _bgmGainDb,
                min: -12.0,
                max: 6.0,
                activeColor: blue,
                onChanged: (v) => setState(() => _bgmGainDb = v),
              ),
              const Padding(
                padding: EdgeInsets.symmetric(vertical: 8),
                child: HigSeparator(),
              ),
              _MixSliderRow(
                label: 'Auto-Ducking Depth',
                valueLabel: '${_duckingDb.toStringAsFixed(1)} dB',
                value: _duckingDb,
                min: -14.0,
                max: 0.0,
                activeColor: indigo,
                onChanged: (v) => setState(() => _duckingDb = v),
              ),
              const SizedBox(height: 12),
              HigTapScale(
                onTap: _remixing ? null : _runAudioRemix,
                child: Container(
                  width: double.infinity,
                  height: 42,
                  alignment: Alignment.center,
                  decoration: BoxDecoration(
                    color: fillQuat,
                    borderRadius: BorderRadius.circular(11),
                  ),
                  child: _remixing
                      ? const CupertinoActivityIndicator(radius: 8)
                      : Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Icon(
                              CupertinoIcons.slider_horizontal_3,
                              size: 15,
                              color: blue,
                            ),
                            const SizedBox(width: 7),
                            Text(
                              'Apply Audio Remix Now',
                              style: TextStyle(
                                fontSize: 13.5,
                                fontWeight: FontWeight.w600,
                                color: blue,
                              ),
                            ),
                          ],
                        ),
                ),
              ),
            ],
          ),
        ),
        const SizedBox(height: 12),

        HigInsetCard(
          radius: 14,
          padding: const EdgeInsets.all(14),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          'VSR Clean Video',
                          style: HigTypography.subhead(
                            context,
                            color: labelCol,
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                        Text(
                          'Remove watermarks & burned-in Chinese subs',
                          style: HigTypography.caption(context, color: secCol),
                        ),
                      ],
                    ),
                  ),
                  CupertinoSwitch(
                    value: _vsrClean,
                    activeTrackColor: green,
                    onChanged: (v) {
                      HapticFeedback.selectionClick();
                      setState(() => _vsrClean = v);
                    },
                  ),
                ],
              ),
              const Padding(
                padding: EdgeInsets.symmetric(vertical: 10),
                child: HigSeparator(),
              ),
              Text(
                'SUBTITLE BURN OUTPUT',
                style: HigTypography.caption2(
                  context,
                  color: secCol,
                  fontWeight: FontWeight.w600,
                ).copyWith(letterSpacing: 0.4),
              ),
              const SizedBox(height: 8),
              HigSegmentedControl<String>(
                groupValue: _hardsubMode,
                onValueChanged: (v) => setState(() => _hardsubMode = v),
                children: const {
                  'id': Padding(
                    padding: EdgeInsets.symmetric(vertical: 6),
                    child: Text(
                      'Target MP4',
                      style:
                          TextStyle(fontSize: 12.5, fontWeight: FontWeight.w600),
                    ),
                  ),
                  'bilingual': Padding(
                    padding: EdgeInsets.symmetric(vertical: 6),
                    child: Text(
                      'Bilingual',
                      style:
                          TextStyle(fontSize: 12.5, fontWeight: FontWeight.w600),
                    ),
                  ),
                  'none': Padding(
                    padding: EdgeInsets.symmetric(vertical: 6),
                    child: Text(
                      'SRT Only',
                      style:
                          TextStyle(fontSize: 12.5, fontWeight: FontWeight.w600),
                    ),
                  ),
                },
              ),
            ],
          ),
        ),
      ],
    );
  }
}

class _VideoPreviewStage extends StatelessWidget {
  final VideoPlayerController? controller;
  final bool videoReady;
  final bool videoError;
  final String thumbnailUrl;
  final bool isPlaying;
  final String timeDisplay;
  final String overlayText;
  final _SubtitleOverlayStyle overlayStyle;
  final VoidCallback onTogglePlay;

  const _VideoPreviewStage({
    required this.controller,
    required this.videoReady,
    required this.videoError,
    required this.thumbnailUrl,
    required this.isPlaying,
    required this.timeDisplay,
    required this.overlayText,
    required this.overlayStyle,
    required this.onTogglePlay,
  });

  @override
  Widget build(BuildContext context) {
    return ClipRRect(
      borderRadius: BorderRadius.circular(18),
      child: AspectRatio(
        aspectRatio: 16 / 10,
        child: GestureDetector(
          onTap: onTogglePlay,
          child: Stack(
            fit: StackFit.expand,
            children: [
              const DecoratedBox(
                decoration: BoxDecoration(
                  gradient: LinearGradient(
                    begin: Alignment.topLeft,
                    end: Alignment.bottomRight,
                    colors: [
                      Color(0xFF1A1F3C),
                      Color(0xFF3A235A),
                      Color(0xFF163B50),
                    ],
                  ),
                ),
              ),
              if (videoReady && controller != null)
                ColoredBox(
                  color: CupertinoColors.black,
                  child: Center(
                    child: AspectRatio(
                      aspectRatio: controller!.value.aspectRatio > 0
                          ? controller!.value.aspectRatio
                          : 16 / 9,
                      child: VideoPlayer(controller!),
                    ),
                  ),
                )
              else
                Image.network(
                  thumbnailUrl,
                  fit: BoxFit.cover,
                  errorBuilder: (_, _, _) => const SizedBox.shrink(),
                ),
              const DecoratedBox(
                decoration: BoxDecoration(
                  gradient: LinearGradient(
                    begin: Alignment.topCenter,
                    end: Alignment.bottomCenter,
                    colors: [
                      Color(0x3D000000),
                      Color(0x0A000000),
                      Color(0x66000000),
                    ],
                  ),
                ),
              ),
              Positioned(
                top: 10,
                left: 10,
                right: 10,
                child: Row(
                  children: [
                    Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 9,
                        vertical: 4.5,
                      ),
                      decoration: BoxDecoration(
                        color: const Color(0x8A000000),
                        borderRadius: BorderRadius.circular(999),
                      ),
                      child: Row(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          Container(
                            width: 6,
                            height: 6,
                            decoration: BoxDecoration(
                              color: isPlaying
                                  ? const Color(0xFF30D158)
                                  : const Color(0xFFFF453A),
                              shape: BoxShape.circle,
                            ),
                          ),
                          const SizedBox(width: 6),
                          Text(
                            timeDisplay,
                            style: const TextStyle(
                              fontSize: 11,
                              fontWeight: FontWeight.w600,
                              color: CupertinoColors.white,
                              fontFeatures: HigTypography.tabularFeatures,
                            ),
                          ),
                        ],
                      ),
                    ),
                    const Spacer(),
                    Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 8,
                        vertical: 4,
                      ),
                      decoration: BoxDecoration(
                        color: const Color(0x8A000000),
                        borderRadius: BorderRadius.circular(999),
                      ),
                      child: Text(
                        videoReady
                            ? 'LIVE'
                            : videoError
                                ? 'PREVIEW'
                                : 'LOADING',
                        style: const TextStyle(
                          fontSize: 9.5,
                          fontWeight: FontWeight.w700,
                          color: CupertinoColors.white,
                          letterSpacing: 0.4,
                        ),
                      ),
                    ),
                  ],
                ),
              ),
              Center(
                child: AnimatedOpacity(
                  opacity: isPlaying ? 0.0 : 1.0,
                  duration: const Duration(milliseconds: 160),
                  child: Container(
                    width: 48,
                    height: 48,
                    decoration: BoxDecoration(
                      color: const Color(0x7A000000),
                      shape: BoxShape.circle,
                      border: Border.all(
                        color: const Color(0x55FFFFFF),
                        width: 1,
                      ),
                    ),
                    child: const Icon(
                      CupertinoIcons.play_fill,
                      size: 20,
                      color: CupertinoColors.white,
                    ),
                  ),
                ),
              ),
              if (overlayText.trim().isNotEmpty)
                Positioned(
                  left: 14,
                  right: 14,
                  bottom: 12,
                  child: Center(child: _buildOverlayBadge(overlayText)),
                ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildOverlayBadge(String text) {
    switch (overlayStyle) {
      case _SubtitleOverlayStyle.yellow:
        return Container(
          padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 6),
          decoration: BoxDecoration(
            color: const Color(0xCC000000),
            borderRadius: BorderRadius.circular(9),
          ),
          child: Text(
            text,
            textAlign: TextAlign.center,
            maxLines: 2,
            overflow: TextOverflow.ellipsis,
            style: const TextStyle(
              fontSize: 13.5,
              fontWeight: FontWeight.w700,
              color: Color(0xFFFFE64D),
              height: 1.25,
            ),
          ),
        );
      case _SubtitleOverlayStyle.apple:
        return Container(
          padding: const EdgeInsets.symmetric(horizontal: 13, vertical: 6),
          decoration: BoxDecoration(
            color: const Color(0xE6FFFFFF),
            borderRadius: BorderRadius.circular(999),
          ),
          child: Text(
            text,
            textAlign: TextAlign.center,
            maxLines: 2,
            overflow: TextOverflow.ellipsis,
            style: const TextStyle(
              fontSize: 12.5,
              fontWeight: FontWeight.w600,
              color: Color(0xFF000000),
              height: 1.25,
            ),
          ),
        );
      case _SubtitleOverlayStyle.pop:
        return Container(
          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
          decoration: BoxDecoration(
            color: const Color(0xFF5856D6),
            borderRadius: BorderRadius.circular(11),
            border: Border.all(color: const Color(0xCCFFFFFF), width: 1.5),
          ),
          child: Text(
            text.toUpperCase(),
            textAlign: TextAlign.center,
            maxLines: 2,
            overflow: TextOverflow.ellipsis,
            style: const TextStyle(
              fontSize: 13.5,
              fontWeight: FontWeight.w800,
              color: CupertinoColors.white,
              height: 1.2,
            ),
          ),
        );
    }
  }
}

/// Multi-track timeline matching `docs/subflow_ios_mockup.html` exactly:
/// - `SUB` row: interactive text-labeled subtitle pills (solid blue active cue,
///   blue-tint inactive cues) that seek on tap.
/// - `DUB` row: indigo-tinted waveform strip scaled by dub gain with tap-to-seek.
class _ReferenceTimelineTracks extends StatelessWidget {
  final List<SubtitleSegment> segments;
  final int selectedCueIndex;
  final double durationSec;
  final double currentSec;
  final bool dubbingEnabled;
  final double dubGainDb;
  final bool previewOriginalZh;
  final ScrollController scrollController;
  final ValueChanged<int> onSelectCue;
  final ValueChanged<double> onSeekSec;

  const _ReferenceTimelineTracks({
    required this.segments,
    required this.selectedCueIndex,
    required this.durationSec,
    required this.currentSec,
    required this.dubbingEnabled,
    required this.dubGainDb,
    required this.previewOriginalZh,
    required this.scrollController,
    required this.onSelectCue,
    required this.onSeekSec,
  });

  static const List<int> _waveHeights = [
    35, 70, 55, 92, 60, 42, 85, 95, 50, 38, 76, 88,
    64, 48, 90, 72, 40, 82, 66, 44, 78, 92, 58, 45,
  ];

  @override
  Widget build(BuildContext context) {
    final secCol = HigColors.resolve(HigColors.secondaryLabel, context);
    final tertCol = HigColors.resolve(HigColors.tertiaryLabel, context);
    final blue = HigColors.resolve(HigColors.blue, context);
    final blueTint = HigColors.resolve(HigColors.blueTint, context);
    final indigo = HigColors.resolve(HigColors.indigo, context);
    final indigoTint = HigColors.resolve(HigColors.indigoTint, context);
    final fillQuat = HigColors.resolve(HigColors.fillQuaternary, context);

    final safeDur = math.max(1.0, durationSec);
    final playheadFrac = (currentSec / safeDur).clamp(0.0, 1.0);
    final gainScale = dubbingEnabled
        ? ((dubGainDb + 6.0) / 15.0).clamp(0.35, 1.0)
        : 0.18;

    return HigInsetCard(
      radius: 14,
      padding: const EdgeInsets.all(11),
      child: Column(
        children: [
          Row(
            children: [
              Text(
                'TIMELINE TRACKS',
                style: HigTypography.caption2(
                  context,
                  color: secCol,
                  fontWeight: FontWeight.w700,
                ).copyWith(letterSpacing: 0.4),
              ),
              const Spacer(),
              Text(
                dubbingEnabled ? 'AI Dub Active' : 'Subtitles Only (Dub Off)',
                style: HigTypography.caption2(
                  context,
                  color: dubbingEnabled ? indigo : secCol,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ],
          ),
          const SizedBox(height: 8),

          // Track 1: SUB text-labeled cue pills (matches mockup)
          Row(
            children: [
              SizedBox(
                width: 32,
                child: Text(
                  'SUB',
                  style: HigTypography.caption2(
                    context,
                    color: secCol,
                    fontWeight: FontWeight.w700,
                  ),
                ),
              ),
              Expanded(
                child: SizedBox(
                  height: 26,
                  child: segments.isEmpty
                      ? Container(
                          alignment: Alignment.centerLeft,
                          padding: const EdgeInsets.symmetric(horizontal: 8),
                          decoration: BoxDecoration(
                            color: fillQuat,
                            borderRadius: BorderRadius.circular(7),
                          ),
                          child: Text(
                            'No subtitle cues',
                            style:
                                HigTypography.caption2(context, color: secCol),
                          ),
                        )
                      : ListView.separated(
                          controller: scrollController,
                          scrollDirection: Axis.horizontal,
                          physics: const BouncingScrollPhysics(),
                          itemCount: segments.length,
                          separatorBuilder: (_, _) => const SizedBox(width: 4),
                          itemBuilder: (ctx, idx) {
                            final seg = segments[idx];
                            final active = idx == selectedCueIndex;
                            final text = previewOriginalZh &&
                                    seg.zhText.trim().isNotEmpty
                                ? seg.zhText
                                : seg.idText;
                            return HigTapScale(
                              onTap: () => onSelectCue(idx),
                              child: AnimatedContainer(
                                duration: const Duration(milliseconds: 140),
                                constraints: const BoxConstraints(
                                  minWidth: 68,
                                  maxWidth: 112,
                                ),
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 7,
                                ),
                                alignment: Alignment.centerLeft,
                                decoration: BoxDecoration(
                                  color: active ? blue : blueTint,
                                  borderRadius: BorderRadius.circular(7),
                                ),
                                child: Text(
                                  text.trim().isEmpty
                                      ? '#${seg.seqIndex + 1}'
                                      : text,
                                  maxLines: 1,
                                  overflow: TextOverflow.ellipsis,
                                  style: TextStyle(
                                    fontSize: 10,
                                    fontWeight: FontWeight.w600,
                                    color: active
                                        ? CupertinoColors.white
                                        : blue,
                                  ),
                                ),
                              ),
                            );
                          },
                        ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 6),

          // Track 2: DUB waveform bar strip (matches mockup)
          Row(
            children: [
              SizedBox(
                width: 32,
                child: Text(
                  'DUB',
                  style: HigTypography.caption2(
                    context,
                    color: secCol,
                    fontWeight: FontWeight.w700,
                  ),
                ),
              ),
              Expanded(
                child: LayoutBuilder(
                  builder: (ctx, box) {
                    return GestureDetector(
                      onTapDown: (d) {
                        final frac =
                            (d.localPosition.dx / box.maxWidth).clamp(0.0, 1.0);
                        HapticFeedback.selectionClick();
                        onSeekSec(frac * safeDur);
                      },
                      child: Container(
                        height: 24,
                        padding: const EdgeInsets.symmetric(horizontal: 6),
                        decoration: BoxDecoration(
                          color: dubbingEnabled ? indigoTint : fillQuat,
                          borderRadius: BorderRadius.circular(7),
                        ),
                        child: Row(
                          mainAxisAlignment: MainAxisAlignment.spaceBetween,
                          crossAxisAlignment: CrossAxisAlignment.center,
                          children: List.generate(_waveHeights.length, (i) {
                            final h =
                                (_waveHeights[i] / 100.0 * 18.0 * gainScale)
                                    .clamp(3.0, 18.0);
                            final barFrac = i / _waveHeights.length;
                            final passed = barFrac <= playheadFrac;
                            return Expanded(
                              child: Center(
                                child: Container(
                                  width: 3,
                                  height: h,
                                  decoration: BoxDecoration(
                                    color: dubbingEnabled
                                        ? (passed
                                            ? indigo
                                            : indigo.withValues(alpha: 0.45))
                                        : tertCol.withValues(alpha: 0.45),
                                    borderRadius: BorderRadius.circular(999),
                                  ),
                                ),
                              ),
                            );
                          }),
                        ),
                      ),
                    );
                  },
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }
}

class _StyleChoicePill extends StatelessWidget {
  final String label;
  final bool selected;
  final VoidCallback onTap;

  const _StyleChoicePill({
    required this.label,
    required this.selected,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final blue = HigColors.resolve(HigColors.blue, context);
    final blueTint = HigColors.resolve(HigColors.blueTint, context);
    final fillQuat = HigColors.resolve(HigColors.fillQuaternary, context);
    final labelCol = HigColors.resolve(HigColors.label, context);

    return Expanded(
      child: HigTapScale(
        onTap: onTap,
        child: Container(
          padding: const EdgeInsets.symmetric(vertical: 8),
          alignment: Alignment.center,
          decoration: BoxDecoration(
            color: selected ? blueTint : fillQuat,
            borderRadius: BorderRadius.circular(10),
            border: Border.all(
              color: selected ? blue : const Color(0x00000000),
              width: 1,
            ),
          ),
          child: Text(
            label,
            style: TextStyle(
              fontSize: 11.5,
              fontWeight: FontWeight.w700,
              color: selected ? blue : labelCol,
            ),
          ),
        ),
      ),
    );
  }
}

class _MixSliderRow extends StatelessWidget {
  final String label;
  final String valueLabel;
  final double value;
  final double min;
  final double max;
  final Color activeColor;
  final ValueChanged<double> onChanged;

  const _MixSliderRow({
    required this.label,
    required this.valueLabel,
    required this.value,
    required this.min,
    required this.max,
    required this.activeColor,
    required this.onChanged,
  });

  @override
  Widget build(BuildContext context) {
    final labelCol = HigColors.resolve(HigColors.label, context);
    return Column(
      children: [
        Row(
          children: [
            Text(
              label,
              style: HigTypography.footnote(
                context,
                color: labelCol,
                fontWeight: FontWeight.w500,
              ),
            ),
            const Spacer(),
            Text(
              valueLabel,
              style: HigTypography.footnote(
                context,
                color: activeColor,
                fontWeight: FontWeight.w700,
                tabular: true,
              ),
            ),
          ],
        ),
        SizedBox(
          width: double.infinity,
          child: CupertinoSlider(
            value: value.clamp(min, max),
            min: min,
            max: max,
            activeColor: activeColor,
            onChanged: onChanged,
          ),
        ),
      ],
    );
  }
}

class _PipelineLogsSheet extends StatelessWidget {
  final JobRecord job;
  final List<JobLogEntry> logs;

  const _PipelineLogsSheet({required this.job, required this.logs});

  @override
  Widget build(BuildContext context) {
    final sheetCard = HigColors.resolve(HigColors.sheetCard, context);
    final labelCol = HigColors.resolve(HigColors.label, context);
    final secCol = HigColors.resolve(HigColors.secondaryLabel, context);
    final blue = HigColors.resolve(HigColors.blue, context);
    final green = HigColors.resolve(HigColors.green, context);
    final red = HigColors.resolve(HigColors.red, context);

    const groups = [
      (
        title: 'Prepare',
        stages: [
          'download',
          'audio_extract',
          'audio_preprocessing',
          'source_separation',
        ],
      ),
      (
        title: 'Transcribe',
        stages: [
          'vad',
          'asr_primary',
          'asr_secondary',
          'diarization',
          'alignment',
        ],
      ),
      (
        title: 'Translate',
        stages: ['emotion_analysis', 'translation', 'subtitle_export'],
      ),
      (
        title: 'Dub & Render',
        stages: ['dubbing', 'hardsub_render'],
      ),
    ];

    final byName = {for (final s in job.stages) s.stageName: s};

    return Column(
      mainAxisSize: MainAxisSize.min,
      children: [
        HigSheetHeader(
          title: 'Pipeline Timeline & Logs',
          subtitle: '${job.statusLabel} · ${job.progress.round()}%',
          closeLabel: 'Done',
        ),
        Flexible(
          child: ListView(
            padding: const EdgeInsets.fromLTRB(16, 12, 16, 24),
            children: [
              HigInsetCard(
                backgroundColor: sheetCard,
                radius: 14,
                padding: const EdgeInsets.all(12),
                child: Row(
                  children: groups.map((g) {
                    final matched = g.stages
                        .map((n) => byName[n])
                        .whereType<JobStage>()
                        .toList();
                    final failed = matched.any((s) => s.status == 'failed');
                    final running = matched.any((s) => s.status == 'running');
                    final done = matched.isNotEmpty &&
                        matched.every(
                          (s) =>
                              s.status == 'completed' || s.status == 'skipped',
                        );
                    final col = failed
                        ? red
                        : running
                            ? blue
                            : done
                                ? green
                                : secCol;
                    return Expanded(
                      child: Column(
                        children: [
                          Icon(
                            failed
                                ? CupertinoIcons.xmark_circle_fill
                                : running
                                    ? CupertinoIcons
                                        .arrow_2_circlepath_circle_fill
                                    : done
                                        ? CupertinoIcons.checkmark_circle_fill
                                        : CupertinoIcons.circle,
                            size: 20,
                            color: col,
                          ),
                          const SizedBox(height: 4),
                          Text(
                            g.title,
                            textAlign: TextAlign.center,
                            style: HigTypography.caption2(
                              context,
                              color: labelCol,
                              fontWeight: FontWeight.w600,
                            ),
                          ),
                        ],
                      ),
                    );
                  }).toList(),
                ),
              ),
              const SizedBox(height: 14),
              Text(
                'LIVE LOGS (${logs.length})',
                style: HigTypography.caption2(
                  context,
                  color: secCol,
                  fontWeight: FontWeight.w700,
                ),
              ),
              const SizedBox(height: 8),
              if (logs.isEmpty)
                HigInsetCard(
                  backgroundColor: sheetCard,
                  padding: const EdgeInsets.all(16),
                  child: Text(
                    'No log entries recorded yet.',
                    style: HigTypography.footnote(context, color: secCol),
                  ),
                )
              else
                HigInsetCard(
                  backgroundColor: sheetCard,
                  radius: 14,
                  padding: const EdgeInsets.all(12),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      for (int i = 0; i < logs.length; i++) ...[
                        if (i > 0)
                          const Padding(
                            padding: EdgeInsets.symmetric(vertical: 6),
                            child: HigSeparator(),
                          ),
                        Text(
                          '[${logs[i].stageName}] ${logs[i].message}',
                          style: HigTypography.caption(
                            context,
                            color: logs[i].level.toUpperCase() == 'ERROR'
                                ? red
                                : labelCol,
                          ),
                        ),
                      ],
                    ],
                  ),
                ),
            ],
          ),
        ),
      ],
    );
  }
}
