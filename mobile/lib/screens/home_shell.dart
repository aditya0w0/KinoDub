import 'dart:async';
import 'package:flutter/cupertino.dart';
import 'package:flutter/services.dart';
import 'package:url_launcher/url_launcher.dart';
import '../models/pipe_models.dart';
import '../models/pipe_preferences.dart';
import '../services/bilibili_parser.dart';
import '../services/pipe_api_client.dart';
import '../services/share_intent_service.dart';
import '../services/social_analytics_repository.dart';
import '../theme/apple_theme.dart';
import '../widgets/job_settings_sheet.dart';
import 'account_screen.dart';
import 'cast_screen.dart';
import 'hitl_review_screen.dart';
import 'job_detail_screen.dart';
import 'settings_screen.dart';
import 'studio_screen.dart';

class ShareBannerState {
  final bool loading;
  final bool isError;
  final String title;
  final String subtitle;
  final String? jobId;

  const ShareBannerState({
    required this.loading,
    required this.isError,
    required this.title,
    required this.subtitle,
    this.jobId,
  });
}

class AppUpdateState {
  final LocalAppVersion localVersion;
  final MobileReleaseInfo? remoteRelease;
  final bool checking;
  final bool downloading;
  final double progress; // 0..1
  final int receivedBytes;
  final int totalBytes;
  final String? statusMessage;
  final String? errorMessage;
  final String? downloadedApkPath;
  final bool needsInstallPermission;

  const AppUpdateState({
    this.localVersion = const LocalAppVersion(versionName: '2.2.0', versionCode: 4),
    this.remoteRelease,
    this.checking = false,
    this.downloading = false,
    this.progress = 0,
    this.receivedBytes = 0,
    this.totalBytes = 0,
    this.statusMessage,
    this.errorMessage,
    this.downloadedApkPath,
    this.needsInstallPermission = false,
  });

  bool get hasUpdate =>
      remoteRelease != null && remoteRelease!.isNewerThan(localVersion);

  AppUpdateState copyWith({
    LocalAppVersion? localVersion,
    MobileReleaseInfo? remoteRelease,
    bool? checking,
    bool? downloading,
    double? progress,
    int? receivedBytes,
    int? totalBytes,
    String? statusMessage,
    bool clearStatus = false,
    String? errorMessage,
    bool clearError = false,
    String? downloadedApkPath,
    bool? needsInstallPermission,
  }) {
    return AppUpdateState(
      localVersion: localVersion ?? this.localVersion,
      remoteRelease: remoteRelease ?? this.remoteRelease,
      checking: checking ?? this.checking,
      downloading: downloading ?? this.downloading,
      progress: progress ?? this.progress,
      receivedBytes: receivedBytes ?? this.receivedBytes,
      totalBytes: totalBytes ?? this.totalBytes,
      statusMessage: clearStatus ? null : (statusMessage ?? this.statusMessage),
      errorMessage: clearError ? null : (errorMessage ?? this.errorMessage),
      downloadedApkPath: downloadedApkPath ?? this.downloadedApkPath,
      needsInstallPermission:
          needsInstallPermission ?? this.needsInstallPermission,
    );
  }
}

class HomeShell extends StatefulWidget {
  final ValueChanged<AppThemeMode>? onThemeModeChanged;
  final VoidCallback? onReplayOnboarding;

  const HomeShell({
    super.key,
    this.onThemeModeChanged,
    this.onReplayOnboarding,
  });

  @override
  State<HomeShell> createState() => _HomeShellState();
}

class _HomeShellState extends State<HomeShell> with WidgetsBindingObserver {
  final ShareIntentService _shareService = ShareIntentService();
  final CupertinoTabController _tabController = CupertinoTabController();
  final SocialAnalyticsRepository _socialRepo =
      const MockSocialAnalyticsRepository();
  final ValueNotifier<int> _shellRevision = ValueNotifier<int>(0);
  StreamSubscription<String>? _shareSub;
  Timer? _pollTimer;

  PipePreferences _prefs = const PipePreferences();
  late PipeApiClient _api;

  DashboardSnapshot? _dashboard;
  List<JobRecord> _jobs = const [];
  List<PublishAccount> _publishAccounts = const [];
  List<CharacterRecord> _characters = const [];
  String? _selectedEditorJobId;
  String? _activeJobLatestLog;
  bool _loadingJobs = true;
  bool _uploadingLocal = false;
  bool _togglingWorker = false;
  String? _connectionError;
  ShareBannerState? _shareBanner;

  AppUpdateState _updateState = const AppUpdateState();

  ParsedBilibiliShare? _clipboardSuggestion;
  String? _dismissedClipboardUrl;

  final Map<String, String> _knownStatuses = {};

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _api = PipeApiClient(baseUrl: _prefs.normalizedServerUrl);
    _shareService.init();
    _bootstrap();
  }

  Future<void> _bootstrap() async {
    final loaded = await PipePreferences.load();
    final localVer = await _shareService.getAppVersion();
    if (!mounted) return;
    setState(() {
      _prefs = loaded;
      _updateState = _updateState.copyWith(localVersion: localVer);
      _api.dispose();
      _api = PipeApiClient(baseUrl: loaded.normalizedServerUrl);
    });

    _shareSub = _shareService.onSharedText.listen(_handleIncomingSharedText);

    final initialShared = await _shareService.getInitialSharedText();
    if (initialShared != null && mounted) {
      await _handleIncomingSharedText(initialShared);
    }

    await _checkClipboardForBilibili();
    await Future.wait([
      _refreshAll(notifyTransitions: false),
      _checkForAppUpdate(silent: true),
    ]);

    _pollTimer = Timer.periodic(const Duration(seconds: 4), (_) {
      if (mounted) {
        _refreshAll(silent: true, notifyTransitions: true);
      }
    });
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.resumed) {
      _checkClipboardForBilibili();
      _refreshAll(silent: true, notifyTransitions: true);
    }
  }

  @override
  void setState(VoidCallback fn) {
    super.setState(fn);
    _shellRevision.value++;
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _pollTimer?.cancel();
    _shareSub?.cancel();
    _shareService.dispose();
    _tabController.dispose();
    _shellRevision.dispose();
    _api.dispose();
    super.dispose();
  }

  Future<void> _checkForAppUpdate({bool silent = false}) async {
    if (!silent && mounted) {
      setState(() {
        _updateState = _updateState.copyWith(
          checking: true,
          clearError: true,
          clearStatus: true,
        );
      });
    }
    try {
      final remote = await _api.getMobileVersion();
      if (!mounted) return;
      final hasNew = remote.isNewerThan(_updateState.localVersion);
      setState(() {
        _updateState = _updateState.copyWith(
          remoteRelease: remote,
          checking: false,
          clearError: true,
          statusMessage: silent
              ? null
              : (hasNew
                  ? 'Update available: ${remote.displayLabel}'
                  : (remote.apkAvailable
                      ? 'You are on the latest build (${_updateState.localVersion.displayLabel}).'
                      : 'No release APK found on PC server yet.')),
        );
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _updateState = _updateState.copyWith(
          checking: false,
          errorMessage: silent ? null : 'Could not check for updates: $e',
        );
      });
    }
  }

  Future<void> _downloadAndInstallUpdate() async {
    if (_updateState.downloading) return;
    HapticFeedback.mediumImpact();

    setState(() {
      _updateState = _updateState.copyWith(
        downloading: true,
        progress: 0,
        receivedBytes: 0,
        totalBytes: _updateState.remoteRelease?.apkSizeBytes ?? 0,
        clearError: true,
        needsInstallPermission: false,
        statusMessage: 'Connecting to Pipe PC server...',
      );
    });

    try {
      final cacheDir = await _shareService.getUpdateCacheDir();
      if (cacheDir == null || cacheDir.isEmpty) {
        throw Exception('Could not access Android cache directory.');
      }

      final remote = _updateState.remoteRelease ?? await _api.getMobileVersion();
      if (!remote.apkAvailable) {
        throw Exception('No APK available on PC server.');
      }
      final savePath = '$cacheDir/pipe-v${remote.version}-b${remote.buildNumber}.apk';

      await _api.downloadMobileApk(
        savePath,
        downloadPath: remote.downloadUrl,
        onProgress: (received, total) {
          if (!mounted) return;
          final effectiveTotal = total > 0 ? total : remote.apkSizeBytes;
          final pct = effectiveTotal > 0
              ? (received / effectiveTotal).clamp(0.0, 1.0)
              : 0.0;
          setState(() {
            _updateState = _updateState.copyWith(
              receivedBytes: received,
              totalBytes: effectiveTotal,
              progress: pct,
              statusMessage: 'Downloading update...',
            );
          });
        },
      );

      if (!mounted) return;
      setState(() {
        _updateState = _updateState.copyWith(
          downloading: false,
          progress: 1.0,
          downloadedApkPath: savePath,
          statusMessage: 'Download complete. Launching Android installer...',
        );
      });

      await _triggerInstallApk(savePath);
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _updateState = _updateState.copyWith(
          downloading: false,
          errorMessage: 'Update failed: $e',
          clearStatus: true,
        );
      });
    }
  }

  Future<void> _triggerInstallApk(String apkPath) async {
    try {
      final outcome = await _shareService.installApk(apkPath);
      if (!mounted) return;
      if (outcome == 'needs_permission') {
        setState(() {
          _updateState = _updateState.copyWith(
            needsInstallPermission: true,
            statusMessage:
                'Enable "Install unknown apps" for Pipe, then tap Install APK again.',
          );
        });
      } else {
        setState(() {
          _updateState = _updateState.copyWith(
            needsInstallPermission: false,
            statusMessage: 'Android installer opened.',
          );
        });
      }
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _updateState = _updateState.copyWith(
          errorMessage: 'Could not launch installer: $e',
        );
      });
    }
  }

  Future<void> _checkClipboardForBilibili() async {
    try {
      final data = await Clipboard.getData('text/plain');
      final text = data?.text;
      if (text == null || text.trim().isEmpty) return;
      final parsed = BilibiliShareParser.parseSingle(text);
      if (parsed == null) return;
      if (parsed.url == _dismissedClipboardUrl) return;
      final alreadyQueued = _jobs.any(
        (j) => (j.config['source_url']?.toString() ?? '') == parsed.url,
      );
      if (alreadyQueued) return;
      if (mounted) {
        setState(() => _clipboardSuggestion = parsed);
      }
    } catch (_) {}
  }

  Future<void> _updatePrefs(PipePreferences next) async {
    final serverChanged =
        next.normalizedServerUrl != _prefs.normalizedServerUrl;
    final themeChanged = next.themeMode != _prefs.themeMode;
    await next.save();
    if (themeChanged) {
      widget.onThemeModeChanged?.call(next.themeMode);
    }
    if (!mounted) return;
    setState(() {
      _prefs = next;
      if (serverChanged) {
        _api.dispose();
        _api = PipeApiClient(baseUrl: next.normalizedServerUrl);
      }
    });
    if (serverChanged) {
      await Future.wait([
        _refreshAll(notifyTransitions: false),
        _checkForAppUpdate(silent: true),
      ]);
    }
  }

  Future<void> _refreshAll({
    bool silent = false,
    bool notifyTransitions = true,
  }) async {
    if (!silent && mounted) {
      setState(() => _loadingJobs = true);
    }
    try {
      final results = await Future.wait([
        _api.getDashboard(),
        _api.listJobs(limit: 60),
      ]);
      final nextDash = results[0] as DashboardSnapshot;
      final nextJobs = results[1] as List<JobRecord>;

      List<PublishAccount> accounts = _publishAccounts;
      List<CharacterRecord> chars = _characters;
      String? latestLog = _activeJobLatestLog;

      try {
        accounts = await _api.listPublishAccounts();
      } catch (_) {}
      try {
        chars = await _api.listCharacters();
      } catch (_) {}

      final activeJob = nextJobs.cast<JobRecord?>().firstWhere(
            (j) => j != null && j.isProcessing,
            orElse: () => null,
          );
      if (activeJob != null) {
        try {
          final logs = await _api.getJobLogs(activeJob.id, limit: 20);
          if (logs.isNotEmpty) {
            latestLog = logs.last.message;
          }
        } catch (_) {}
      } else {
        latestLog = null;
      }

      if (notifyTransitions) {
        _fireJobTransitionNotifications(nextJobs);
      } else {
        for (final j in nextJobs) {
          _knownStatuses[j.id] = j.status;
        }
      }

      if (!mounted) return;
      setState(() {
        _dashboard = nextDash;
        _jobs = nextJobs;
        _publishAccounts = accounts;
        _characters = chars;
        _activeJobLatestLog = latestLog;
        _connectionError = null;
        _loadingJobs = false;
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _connectionError = e.toString();
        _loadingJobs = false;
      });
    }
  }

  void _fireJobTransitionNotifications(List<JobRecord> nextJobs) {
    for (final job in nextJobs) {
      final prev = _knownStatuses[job.id];
      _knownStatuses[job.id] = job.status;
      if (prev == null || prev == job.status) continue;

      final notifId = job.id.hashCode & 0x7FFFFFFF;
      if (job.status == 'completed') {
        HapticFeedback.heavyImpact();
        _shareService.showNotification(
          id: notifId,
          title: 'Render complete',
          body: job.cleanTitle,
        );
      } else if (job.status == 'awaiting_review') {
        HapticFeedback.mediumImpact();
        _shareService.showNotification(
          id: notifId,
          title: 'Ready for review',
          body: job.cleanTitle,
        );
      } else if (job.status == 'failed') {
        _shareService.showNotification(
          id: notifId,
          title: 'Job failed',
          body:
              '${job.cleanTitle}: ${job.errorMessage ?? "Open logs for details"}',
        );
      }
    }
  }

  Future<void> _handleIncomingSharedText(String rawText) async {
    if (!mounted) return;
    _tabController.index = 0;

    final parsed = BilibiliShareParser.parseSingle(rawText);
    if (parsed == null) {
      setState(() {
        _shareBanner = const ShareBannerState(
          loading: false,
          isError: true,
          title: 'Unsupported link',
          subtitle:
              'Expected a Bilibili link (bilibili.com, b23.tv, bilibili.tv, or bili2233.cn).',
        );
      });
      return;
    }

    if (_prefs.autoSubmitOnShare) {
      HapticFeedback.mediumImpact();
      await _submitSingleUrl(
        url: parsed.url,
        title: parsed.title,
        mode: _prefs.mode,
        fromShare: true,
      );
    } else {
      final chosenMode = await _showCupertinoShareActionSheet(parsed);
      if (chosenMode != null && mounted) {
        HapticFeedback.mediumImpact();
        await _submitSingleUrl(
          url: parsed.url,
          title: parsed.title,
          mode: chosenMode,
          fromShare: true,
        );
      }
    }
  }

  Future<SharePipelineMode?> _showCupertinoShareActionSheet(
    ParsedBilibiliShare parsed,
  ) {
    return showCupertinoModalPopup<SharePipelineMode>(
      context: context,
      builder: (ctx) => CupertinoActionSheet(
        title: Text(parsed.title ?? 'Shared from Bilibili'),
        message: Text(parsed.url),
        actions: [
          for (final m in SharePipelineMode.values)
            CupertinoActionSheetAction(
              isDefaultAction: m == _prefs.mode,
              onPressed: () => Navigator.of(ctx).pop(m),
              child: Text(m.label),
            ),
        ],
        cancelButton: CupertinoActionSheetAction(
          isDestructiveAction: true,
          onPressed: () => Navigator.of(ctx).pop(),
          child: const Text('Cancel'),
        ),
      ),
    );
  }

  Future<void> _submitSingleUrl({
    required String url,
    String? title,
    SharePipelineMode? mode,
    String? targetLanguage,
    bool fromShare = false,
  }) async {
    final activeMode = mode ?? _prefs.mode;
    final activeLang = targetLanguage ?? _prefs.targetLanguage;
    setState(() {
      _clipboardSuggestion = null;
      _dismissedClipboardUrl = url;
      _shareBanner = ShareBannerState(
        loading: true,
        isError: false,
        title: fromShare ? 'Queueing shared video' : 'Queueing video',
        subtitle:
            '${activeMode.shortLabel} (${activeLang.toUpperCase()}): ${title ?? url}',
      );
    });

    try {
      final job = await _api.createJobFromUrl(
        url: url,
        title: title,
        prefs: _prefs,
        overrideMode: activeMode,
        overrideTargetLanguage: activeLang,
      );
      _knownStatuses[job.id] = job.status;
      if (!mounted) return;
      HapticFeedback.lightImpact();
      setState(() {
        _shareBanner = ShareBannerState(
          loading: false,
          isError: false,
          title: 'Queued in ${activeMode.shortLabel}',
          subtitle: job.cleanTitle,
          jobId: job.id,
        );
      });
      await _refreshAll(silent: true, notifyTransitions: false);
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _shareBanner = ShareBannerState(
          loading: false,
          isError: true,
          title: 'Could not queue video',
          subtitle: e.toString(),
        );
      });
    }
  }

  Future<void> _submitBatchUrls(
    List<String> urls, {
    SharePipelineMode? mode,
    String? targetLanguage,
  }) async {
    if (urls.isEmpty) return;
    final activeMode = mode ?? _prefs.mode;
    final activeLang = targetLanguage ?? _prefs.targetLanguage;
    HapticFeedback.mediumImpact();
    setState(() {
      _shareBanner = ShareBannerState(
        loading: true,
        isError: false,
        title: 'Queueing ${urls.length} videos',
        subtitle:
            '${activeMode.shortLabel} (${activeLang.toUpperCase()}) · Hands-free',
      );
    });
    try {
      final res = await _api.createJobsBatch(
        urls: urls,
        prefs: _prefs,
        overrideMode: activeMode,
        overrideTargetLanguage: activeLang,
      );
      for (final j in res.jobs) {
        _knownStatuses[j.id] = j.status;
      }
      if (!mounted) return;
      setState(() {
        _shareBanner = ShareBannerState(
          loading: false,
          isError: false,
          title: 'Queued ${res.jobs.length} videos',
          subtitle: res.errorCount > 0
              ? '${res.errorCount} invalid URL(s) skipped.'
              : 'Running hands-free on PC GPU.',
        );
      });
      await _refreshAll(silent: true, notifyTransitions: false);
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _shareBanner = ShareBannerState(
          loading: false,
          isError: true,
          title: 'Batch queue failed',
          subtitle: e.toString(),
        );
      });
    }
  }

  Future<void> _uploadLocalFiles(List<String> filePaths) async {
    if (filePaths.isEmpty || _uploadingLocal) return;
    HapticFeedback.mediumImpact();
    setState(() {
      _uploadingLocal = true;
      _shareBanner = ShareBannerState(
        loading: true,
        isError: false,
        title: filePaths.length == 1
            ? 'Uploading video to PC'
            : 'Uploading ${filePaths.length} videos to PC',
        subtitle:
            '${_prefs.mode.shortLabel} (${_prefs.targetLanguage.toUpperCase()}) · ${_prefs.qualityPreset.label} preset',
      );
    });
    try {
      final created = await _api.uploadLocalVideos(
        filePaths: filePaths,
        prefs: _prefs,
      );
      for (final j in created) {
        _knownStatuses[j.id] = j.status;
      }
      if (!mounted) return;
      HapticFeedback.lightImpact();
      setState(() {
        _uploadingLocal = false;
        _shareBanner = ShareBannerState(
          loading: false,
          isError: false,
          title: created.length == 1
              ? 'Uploaded & queued'
              : 'Uploaded ${created.length} videos',
          subtitle: created.isNotEmpty
              ? created.first.cleanTitle
              : 'Queued on PC GPU.',
          jobId: created.isNotEmpty ? created.first.id : null,
        );
      });
      await _refreshAll(silent: true, notifyTransitions: false);
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _uploadingLocal = false;
        _shareBanner = ShareBannerState(
          loading: false,
          isError: true,
          title: 'Upload failed',
          subtitle: e.toString(),
        );
      });
    }
  }

  Future<void> _applyJobSettings(
    JobRecord job,
    JobSettingsResult settings,
  ) async {
    HapticFeedback.mediumImpact();
    setState(() {
      _shareBanner = ShareBannerState(
        loading: true,
        isError: false,
        title: 'Applying ${settings.preset.label} preset',
        subtitle: job.cleanTitle,
      );
    });
    try {
      await _api.approveJob(
        job.id,
        removeWatermark: settings.vsrClean,
        removeHardsubs: settings.vsrClean,
        enableDubbing: settings.mode == SharePipelineMode.dracinMode,
        ttsModel: settings.preset.profile.ttsModel,
        dubbingAudioMode: _prefs.dubbingAudioMode,
        dubbingMix: settings.preset.profile.dubbingMix,
      );
      if (!mounted) return;
      HapticFeedback.lightImpact();
      setState(() {
        _shareBanner = ShareBannerState(
          loading: false,
          isError: false,
          title: 'Re-rendering with ${settings.preset.label}',
          subtitle: job.cleanTitle,
          jobId: job.id,
        );
      });
      await _refreshAll(silent: true, notifyTransitions: false);
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _shareBanner = ShareBannerState(
          loading: false,
          isError: true,
          title: 'Could not apply settings',
          subtitle: e.toString(),
        );
      });
    }
  }

  Future<void> _toggleWorker(bool start) async {
    HapticFeedback.selectionClick();
    setState(() => _togglingWorker = true);
    try {
      await _api.setWorkerRunning(start);
      await Future.delayed(const Duration(milliseconds: 600));
      await _refreshAll(silent: true, notifyTransitions: false);
    } catch (e) {
      if (mounted) {
        setState(() {
          _shareBanner = ShareBannerState(
            loading: false,
            isError: true,
            title: 'Worker action failed',
            subtitle: e.toString(),
          );
        });
      }
    } finally {
      if (mounted) setState(() => _togglingWorker = false);
    }
  }

  Future<void> _openWebUi([String? path]) async {
    final base = _prefs.normalizedServerUrl;
    final uri = Uri.parse(path == null ? base : '$base$path');
    if (await canLaunchUrl(uri)) {
      await launchUrl(uri, mode: LaunchMode.externalApplication);
    }
  }

  void _openJobDetail(JobRecord job) {
    HapticFeedback.selectionClick();
    Navigator.of(context).push(
      CupertinoPageRoute<void>(
        builder: (_) => JobDetailScreen(
          initialJob: job,
          api: _api,
          prefs: _prefs,
          publishAccounts: _publishAccounts,
          onJobMutated: () => _refreshAll(silent: true),
        ),
      ),
    );
  }

  JobRecord? get _activeEditorJob {
    if (_jobs.isEmpty) return null;
    if (_selectedEditorJobId != null) {
      for (final j in _jobs) {
        if (j.id == _selectedEditorJobId) return j;
      }
    }
    for (final j in _jobs) {
      if (j.status == 'awaiting_review') return j;
    }
    for (final j in _jobs) {
      if (j.status == 'completed') return j;
    }
    return _jobs.first;
  }

  void _openJobInEditorTab(JobRecord job) {
    HapticFeedback.selectionClick();
    setState(() => _selectedEditorJobId = job.id);
    _tabController.index = 1;
  }

  void _openCastPage() {
    HapticFeedback.selectionClick();
    Navigator.of(context).push(
      CupertinoPageRoute<void>(
        builder: (_) => ValueListenableBuilder<int>(
          valueListenable: _shellRevision,
          builder: (_, _, _) => CastScreen(
            characters: _characters,
            onRefresh: () => _refreshAll(silent: true),
            onCreateCharacter: (name, style, notes) async {
              await _api.createCharacter(
                displayName: name,
                speakingStyle: style,
                notes: notes,
              );
              await _refreshAll(silent: true);
            },
            onUpdateCharacter: (id, name, style, notes) async {
              await _api.updateCharacter(
                id,
                displayName: name,
                speakingStyle: style,
                notes: notes,
              );
              await _refreshAll(silent: true);
            },
            onDeleteCharacter: (id) async {
              await _api.deleteCharacter(id);
              await _refreshAll(silent: true);
            },
          ),
        ),
      ),
    );
  }

  void _openSettingsPage() {
    HapticFeedback.selectionClick();
    Navigator.of(context).push(
      CupertinoPageRoute<void>(
        builder: (_) => ValueListenableBuilder<int>(
          valueListenable: _shellRevision,
          builder: (ctx, _, _) => SettingsScreen(
            prefs: _prefs,
            publishAccounts: _publishAccounts,
            updateState: _updateState,
            onCheckForUpdate: () => _checkForAppUpdate(silent: false),
            onDownloadAndInstallUpdate: _downloadAndInstallUpdate,
            onInstallDownloadedApk: () {
              final path = _updateState.downloadedApkPath;
              if (path != null) {
                _triggerInstallApk(path);
              }
            },
            onSavePrefs: _updatePrefs,
            onReplayOnboarding: () {
              Navigator.of(ctx).pop();
              widget.onReplayOnboarding?.call();
            },
            onTestConnection: (url) async {
              final client = PipeApiClient(baseUrl: url);
              try {
                return await client.getDashboard();
              } finally {
                client.dispose();
              }
            },
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final barBg = CupertinoDynamicColor.resolve(
      AppleColors.barBackground,
      context,
    );
    final sepColor = CupertinoDynamicColor.resolve(
      AppleColors.separator,
      context,
    );
    final accent = CupertinoDynamicColor.resolve(AppleColors.accent, context);
    final secondary = CupertinoDynamicColor.resolve(
      AppleColors.secondaryLabel,
      context,
    );

    final hasUpdate = _updateState.hasUpdate;

    return CupertinoTabScaffold(
      controller: _tabController,
      tabBar: CupertinoTabBar(
        backgroundColor: barBg,
        activeColor: accent,
        inactiveColor: secondary,
        border: Border(top: BorderSide(color: sepColor, width: 0.5)),
        items: [
          const BottomNavigationBarItem(
            icon: Icon(CupertinoIcons.house),
            activeIcon: Icon(CupertinoIcons.house_fill),
            label: 'Studio',
          ),
          const BottomNavigationBarItem(
            icon: Icon(CupertinoIcons.captions_bubble),
            activeIcon: Icon(CupertinoIcons.captions_bubble_fill),
            label: 'Editor',
          ),
          BottomNavigationBarItem(
            icon: _AccountTabIcon(hasUpdate: hasUpdate, active: false),
            activeIcon: _AccountTabIcon(hasUpdate: hasUpdate, active: true),
            label: 'Account',
          ),
        ],
      ),
      tabBuilder: (context, index) {
        switch (index) {
          case 0:
            return StudioScreen(
              prefs: _prefs,
              dashboard: _dashboard,
              jobs: _jobs,
              activeJobLatestLog: _activeJobLatestLog,
              loading: _loadingJobs,
              uploadingLocal: _uploadingLocal,
              togglingWorker: _togglingWorker,
              connectionError: _connectionError,
              shareBanner: _shareBanner,
              clipboardSuggestion: _clipboardSuggestion,
              updateState: _updateState,
              thumbnailUrlFor: _api.thumbnailUrl,
              onOpenUpdateSettings: _openSettingsPage,
              onDownloadUpdate: _downloadAndInstallUpdate,
              onDismissBanner: () => setState(() => _shareBanner = null),
              onDismissClipboard: () => setState(() {
                _dismissedClipboardUrl = _clipboardSuggestion?.url;
                _clipboardSuggestion = null;
              }),
              onQueueClipboard: () {
                final c = _clipboardSuggestion;
                if (c != null) {
                  _submitSingleUrl(url: c.url, title: c.title);
                }
              },
              onSavePrefs: _updatePrefs,
              onApplyJobSettings: _applyJobSettings,
              onUploadLocalFiles: _uploadLocalFiles,
              onToggleWorker: _toggleWorker,
              onRefresh: () => _refreshAll(notifyTransitions: true),
              onSubmitUrl: (raw, {mode, targetLanguage}) {
                final parsed = BilibiliShareParser.parseSingle(raw);
                if (parsed == null) {
                  setState(() {
                    _shareBanner = const ShareBannerState(
                      loading: false,
                      isError: true,
                      title: 'Invalid Bilibili link',
                      subtitle:
                          'Use a bilibili.com, b23.tv, bilibili.tv, or bili2233.cn URL.',
                    );
                  });
                  return;
                }
                _submitSingleUrl(
                  url: parsed.url,
                  title: parsed.title,
                  mode: mode,
                  targetLanguage: targetLanguage,
                );
              },
              onSubmitBatch: (urls, {mode, targetLanguage}) =>
                  _submitBatchUrls(
                urls,
                mode: mode,
                targetLanguage: targetLanguage,
              ),
              onOpenJob: _openJobDetail,
              onOpenEditor: _openJobInEditorTab,
              onCancelJob: (id) async {
                await _api.cancelJob(id);
                await _refreshAll(silent: true);
              },
              onRetryJob: (id) async {
                await _api.retryJob(id);
                await _refreshAll(silent: true);
              },
              onDeleteJob: (id) async {
                await _api.deleteJob(id);
                await _refreshAll(silent: true);
              },
              onOpenWebUi: _openWebUi,
              onOpenAccount: () => _tabController.index = 2,
              onOpenSettings: _openSettingsPage,
            );
          case 1:
            return HitlReviewScreen(
              job: _activeEditorJob,
              availableJobs: _jobs,
              api: _api,
              prefs: _prefs,
              embeddedInTab: true,
              onBackToStudio: () => _tabController.index = 0,
              onSelectJob: (j) => setState(() => _selectedEditorJobId = j.id),
              onJobApproved: () => _refreshAll(silent: true),
              onOpenCast: _openCastPage,
            );
          case 2:
          default:
            return AccountScreen(
              repository: _socialRepo,
              prefs: _prefs,
              publishAccounts: _publishAccounts,
              characterCount: _characters.length,
              completedJobCount:
                  _jobs.where((j) => j.status == 'completed').length,
              serverOnline:
                  _dashboard?.workerOnline == true && _connectionError == null,
              updateState: _updateState,
              onOpenCast: _openCastPage,
              onOpenSettings: _openSettingsPage,
              onThemeModeChanged: (mode) =>
                  _updatePrefs(_prefs.copyWith(themeMode: mode)),
              onReplayOnboarding: widget.onReplayOnboarding,
            );
        }
      },
    );
  }
}

class _AccountTabIcon extends StatelessWidget {
  final bool hasUpdate;
  final bool active;

  const _AccountTabIcon({
    required this.hasUpdate,
    required this.active,
  });

  @override
  Widget build(BuildContext context) {
    final icon = Icon(
      active
          ? CupertinoIcons.person_crop_circle_fill
          : CupertinoIcons.person_crop_circle,
    );
    if (!hasUpdate) return icon;
    final badgeCol = CupertinoDynamicColor.resolve(
      AppleColors.statusError,
      context,
    );
    return Stack(
      clipBehavior: Clip.none,
      children: [
        icon,
        Positioned(
          right: -3,
          top: -2,
          child: Container(
            width: 8,
            height: 8,
            decoration: BoxDecoration(
              color: badgeCol,
              shape: BoxShape.circle,
            ),
          ),
        ),
      ],
    );
  }
}
