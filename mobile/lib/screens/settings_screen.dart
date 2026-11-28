import 'package:flutter/cupertino.dart';
import 'package:flutter/services.dart';
import '../core/theme/hig_colors.dart';
import '../core/theme/hig_typography.dart';
import '../core/widgets/hig_components.dart';
import '../models/pipe_models.dart';
import '../models/pipe_preferences.dart';
import 'home_shell.dart';

class SettingsScreen extends StatefulWidget {
  final PipePreferences prefs;
  final List<PublishAccount> publishAccounts;
  final AppUpdateState updateState;
  final Future<void> Function() onCheckForUpdate;
  final Future<void> Function() onDownloadAndInstallUpdate;
  final VoidCallback onInstallDownloadedApk;
  final Future<void> Function(PipePreferences next) onSavePrefs;
  final Future<DashboardSnapshot> Function(String url) onTestConnection;
  final VoidCallback? onReplayOnboarding;

  const SettingsScreen({
    super.key,
    required this.prefs,
    required this.publishAccounts,
    required this.updateState,
    required this.onCheckForUpdate,
    required this.onDownloadAndInstallUpdate,
    required this.onInstallDownloadedApk,
    required this.onSavePrefs,
    required this.onTestConnection,
    this.onReplayOnboarding,
  });

  @override
  State<SettingsScreen> createState() => _SettingsScreenState();
}

class _SettingsScreenState extends State<SettingsScreen> {
  late TextEditingController _serverController;
  late TextEditingController _tagsController;
  bool _testing = false;
  String? _testResult;
  bool _testOk = false;
  bool _showAdvancedOverrides = false;

  @override
  void initState() {
    super.initState();
    _serverController = TextEditingController(text: widget.prefs.serverUrl);
    _tagsController =
        TextEditingController(text: widget.prefs.autoPublishCaptionSuffix);
  }

  @override
  void didUpdateWidget(covariant SettingsScreen oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.prefs.serverUrl != widget.prefs.serverUrl &&
        _serverController.text != widget.prefs.serverUrl) {
      _serverController.text = widget.prefs.serverUrl;
    }
    if (oldWidget.prefs.autoPublishCaptionSuffix !=
            widget.prefs.autoPublishCaptionSuffix &&
        _tagsController.text != widget.prefs.autoPublishCaptionSuffix) {
      _tagsController.text = widget.prefs.autoPublishCaptionSuffix;
    }
  }

  @override
  void dispose() {
    _serverController.dispose();
    _tagsController.dispose();
    super.dispose();
  }

  Future<void> _runConnectionTest() async {
    final url = _serverController.text.trim();
    if (url.isEmpty) return;
    HapticFeedback.selectionClick();
    setState(() {
      _testing = true;
      _testResult = null;
    });
    final sw = Stopwatch()..start();
    try {
      final dash = await widget.onTestConnection(url);
      sw.stop();
      await widget.onSavePrefs(widget.prefs.copyWith(serverUrl: url));
      if (!mounted) return;
      HapticFeedback.lightImpact();
      setState(() {
        _testing = false;
        _testOk = true;
        _testResult =
            'Connected (${sw.elapsedMilliseconds}ms) · ${dash.gpuName ?? "Pipe"}';
      });
    } catch (e) {
      sw.stop();
      if (!mounted) return;
      setState(() {
        _testing = false;
        _testOk = false;
        _testResult = 'Failed: $e';
      });
    }
  }

  Future<void> _pickOption({
    required String title,
    required Map<String, String> options,
    required String current,
    required ValueChanged<String> onSelected,
  }) async {
    HapticFeedback.selectionClick();
    final picked = await showCupertinoModalPopup<String>(
      context: context,
      builder: (ctx) => CupertinoActionSheet(
        title: Text(title),
        actions: [
          for (final entry in options.entries)
            CupertinoActionSheetAction(
              isDefaultAction: entry.key == current,
              onPressed: () => Navigator.of(ctx).pop(entry.key),
              child: Text(entry.value),
            ),
        ],
        cancelButton: CupertinoActionSheetAction(
          onPressed: () => Navigator.of(ctx).pop(),
          child: const Text('Cancel'),
        ),
      ),
    );
    if (picked != null && picked != current) {
      onSelected(picked);
    }
  }

  Future<void> _pickServerPreset() async {
    await _pickOption(
      title: 'PC server address',
      current: _serverController.text.trim(),
      options: const {
        PipePreferences.defaultServerUrl: 'Tailscale HTTPS (recommended)',
        'http://192.168.1.9:5173': 'Local Wi-Fi (192.168.1.9:5173)',
        'http://100.68.171.22:8000': 'Tailscale IP (100.68.171.22:8000)',
      },
      onSelected: (v) {
        _serverController.text = v;
        _runConnectionTest();
      },
    );
  }

  String _fmtMb(int bytes) {
    if (bytes <= 0) return '0.0 MB';
    return '${(bytes / (1024 * 1024)).toStringAsFixed(1)} MB';
  }

  @override
  Widget build(BuildContext context) {
    final p = widget.prefs;
    final u = widget.updateState;
    final bg = HigColors.resolve(HigColors.groupedBackground, context);
    final labelCol = HigColors.resolve(HigColors.label, context);
    final secCol = HigColors.resolve(HigColors.secondaryLabel, context);
    final fillQuat = HigColors.resolve(HigColors.fillQuaternary, context);
    final fillTert = HigColors.resolve(HigColors.fillTertiary, context);
    final blue = HigColors.resolve(HigColors.blue, context);
    final green = HigColors.resolve(HigColors.green, context);
    final red = HigColors.resolve(HigColors.red, context);

    final vsrEnabled = p.removeWatermark || p.removeHardsubs;

    return CupertinoPageScaffold(
      backgroundColor: bg,
      child: CustomScrollView(
        physics: const BouncingScrollPhysics(),
        slivers: [
          CupertinoSliverNavigationBar(
            largeTitle: const Text('Settings'),
            backgroundColor: HigColors.resolve(HigColors.glassBar, context),
            border: Border(
              bottom: BorderSide(
                color: HigColors.resolve(HigColors.separator, context)
                    .withValues(alpha: 0.45),
                width: 0.5,
              ),
            ),
          ),
          SliverPadding(
            padding: const EdgeInsets.only(bottom: 114),
            sliver: SliverList(
              delegate: SliverChildListDelegate([
                // 1. In-App OTA Update Card (Preserved)
                Padding(
                  padding: const EdgeInsets.fromLTRB(16, 12, 16, 4),
                  child: HigInsetCard(
                    radius: 16,
                    borderColor: u.hasUpdate ? blue : null,
                    borderWidth: u.hasUpdate ? 1.2 : 0.5,
                    padding: const EdgeInsets.all(15),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Row(
                          children: [
                            Icon(
                              CupertinoIcons.arrow_down_circle_fill,
                              size: 20,
                              color: u.hasUpdate ? blue : green,
                            ),
                            const SizedBox(width: 8),
                            Expanded(
                              child: Text(
                                'App Update (OTA from PC)',
                                style: HigTypography.subhead(
                                  context,
                                  color: labelCol,
                                  fontWeight: FontWeight.w700,
                                ),
                              ),
                            ),
                          ],
                        ),
                        const SizedBox(height: 8),
                        Text(
                          'Installed: ${u.localVersion.displayLabel}',
                          style: HigTypography.footnote(
                            context,
                            color: labelCol,
                            tabular: true,
                          ),
                        ),
                        const SizedBox(height: 2),
                        Text(
                          u.remoteRelease == null
                              ? 'PC Server: Not checked yet'
                              : u.remoteRelease!.apkAvailable
                                  ? 'PC Server: ${u.remoteRelease!.displayLabel} · ${u.remoteRelease!.formattedSize}'
                                  : 'PC Server: ${u.remoteRelease!.displayLabel} (APK not built yet)',
                          style: HigTypography.caption(
                            context,
                            color: secCol,
                            tabular: true,
                          ),
                        ),
                        if (u.remoteRelease != null &&
                            u.remoteRelease!.changelog.isNotEmpty) ...[
                          const SizedBox(height: 10),
                          Container(
                            width: double.infinity,
                            padding: const EdgeInsets.all(10),
                            decoration: BoxDecoration(
                              color: fillQuat,
                              borderRadius: BorderRadius.circular(10),
                            ),
                            child: Text(
                              u.remoteRelease!.changelog,
                              style:
                                  HigTypography.caption(context, color: secCol),
                            ),
                          ),
                        ],
                        if (u.downloading) ...[
                          const SizedBox(height: 12),
                          ClipRRect(
                            borderRadius: BorderRadius.circular(999),
                            child: SizedBox(
                              height: 6,
                              width: double.infinity,
                              child: Stack(
                                children: [
                                  Container(color: fillTert),
                                  FractionallySizedBox(
                                    widthFactor: u.progress.clamp(0.0, 1.0),
                                    child: Container(color: blue),
                                  ),
                                ],
                              ),
                            ),
                          ),
                          const SizedBox(height: 6),
                          Text(
                            'Downloading ${_fmtMb(u.receivedBytes)} / ${_fmtMb(u.totalBytes)} (${(u.progress * 100).round()}%)',
                            style: HigTypography.caption(
                              context,
                              color: blue,
                              tabular: true,
                            ),
                          ),
                        ],
                        if (u.statusMessage != null && !u.downloading) ...[
                          const SizedBox(height: 8),
                          Text(
                            u.statusMessage!,
                            style: HigTypography.footnote(
                              context,
                              color: u.needsInstallPermission ? blue : green,
                              fontWeight: FontWeight.w500,
                            ),
                          ),
                        ],
                        if (u.errorMessage != null) ...[
                          const SizedBox(height: 8),
                          Text(
                            u.errorMessage!,
                            style: HigTypography.footnote(context, color: red),
                          ),
                        ],
                        const SizedBox(height: 12),
                        Row(
                          children: [
                            Expanded(
                              child: HigTapScale(
                                onTap: (u.checking || u.downloading)
                                    ? null
                                    : () => widget.onCheckForUpdate(),
                                child: Container(
                                  height: 42,
                                  alignment: Alignment.center,
                                  decoration: BoxDecoration(
                                    color: fillQuat,
                                    borderRadius: BorderRadius.circular(11),
                                  ),
                                  child: u.checking
                                      ? const CupertinoActivityIndicator(
                                          radius: 8,
                                        )
                                      : Text(
                                          'Check Update',
                                          style: TextStyle(
                                            fontSize: 14,
                                            fontWeight: FontWeight.w600,
                                            color: labelCol,
                                          ),
                                        ),
                                ),
                              ),
                            ),
                            if (u.remoteRelease?.apkAvailable == true) ...[
                              const SizedBox(width: 8),
                              Expanded(
                                child: HigTapScale(
                                  onTap: u.downloading
                                      ? null
                                      : (u.needsInstallPermission &&
                                              u.downloadedApkPath != null)
                                          ? widget.onInstallDownloadedApk
                                          : () =>
                                              widget.onDownloadAndInstallUpdate(),
                                  child: Container(
                                    height: 42,
                                    alignment: Alignment.center,
                                    decoration: BoxDecoration(
                                      color: blue,
                                      borderRadius: BorderRadius.circular(11),
                                    ),
                                    child: Text(
                                      u.needsInstallPermission
                                          ? 'Install APK'
                                          : u.hasUpdate
                                              ? 'Update Now'
                                              : 'Reinstall APK',
                                      style: const TextStyle(
                                        fontSize: 14,
                                        fontWeight: FontWeight.w600,
                                        color: CupertinoColors.white,
                                      ),
                                    ),
                                  ),
                                ),
                              ),
                            ],
                          ],
                        ),
                      ],
                    ),
                  ),
                ),

                // 2. PC Server (Preserved)
                CupertinoListSection.insetGrouped(
                  header: const Text('PC SERVER'),
                  backgroundColor: bg,
                  children: [
                    Padding(
                      padding: const EdgeInsets.fromLTRB(16, 12, 16, 10),
                      child: CupertinoTextField(
                        controller: _serverController,
                        keyboardType: TextInputType.url,
                        placeholder: PipePreferences.defaultServerUrl,
                        padding: const EdgeInsets.all(11),
                      ),
                    ),
                    CupertinoListTile.notched(
                      title: const Text('Choose preset address'),
                      trailing: const CupertinoListTileChevron(),
                      onTap: _pickServerPreset,
                    ),
                    CupertinoListTile.notched(
                      title: Text(
                        _testing
                            ? 'Testing connection...'
                            : 'Save and test connection',
                        style: TextStyle(
                          color: blue,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                      trailing: _testing
                          ? const CupertinoActivityIndicator(radius: 8)
                          : null,
                      onTap: _testing ? null : _runConnectionTest,
                    ),
                    if (_testResult != null)
                      CupertinoListTile.notched(
                        title: Text(
                          _testResult!,
                          style: TextStyle(
                            fontSize: 13,
                            color: _testOk ? green : red,
                          ),
                        ),
                      ),
                  ],
                ),

                // 3. Appearance & Welcome Intro
                CupertinoListSection.insetGrouped(
                  header: const Text('APPEARANCE & INTRO'),
                  backgroundColor: bg,
                  children: [
                    Padding(
                      padding: const EdgeInsets.fromLTRB(16, 10, 16, 10),
                      child: Row(
                        children: [
                          Text(
                            'Theme',
                            style: TextStyle(fontSize: 16, color: labelCol),
                          ),
                          const Spacer(),
                          SizedBox(
                            width: 210,
                            child: HigSegmentedControl<AppThemeMode>(
                              groupValue: p.themeMode,
                              onValueChanged: (next) =>
                                  widget.onSavePrefs(p.copyWith(themeMode: next)),
                              children: const {
                                AppThemeMode.system: Padding(
                                  padding: EdgeInsets.symmetric(vertical: 4),
                                  child: Text(
                                    'System',
                                    style: TextStyle(
                                      fontSize: 12.5,
                                      fontWeight: FontWeight.w600,
                                    ),
                                  ),
                                ),
                                AppThemeMode.light: Padding(
                                  padding: EdgeInsets.symmetric(vertical: 4),
                                  child: Text(
                                    'Light',
                                    style: TextStyle(
                                      fontSize: 12.5,
                                      fontWeight: FontWeight.w600,
                                    ),
                                  ),
                                ),
                                AppThemeMode.dark: Padding(
                                  padding: EdgeInsets.symmetric(vertical: 4),
                                  child: Text(
                                    'Dark',
                                    style: TextStyle(
                                      fontSize: 12.5,
                                      fontWeight: FontWeight.w600,
                                    ),
                                  ),
                                ),
                              },
                            ),
                          ),
                        ],
                      ),
                    ),
                    if (widget.onReplayOnboarding != null)
                      CupertinoListTile.notched(
                        title: const Text('Replay Welcome Intro'),
                        subtitle: const Text(
                          'View the 4-step Pipe Studio overview again.',
                        ),
                        trailing: const CupertinoListTileChevron(),
                        onTap: () {
                          HapticFeedback.selectionClick();
                          widget.onReplayOnboarding!();
                        },
                      ),
                  ],
                ),

                // 4. Clean Preset-Bound Default Workflow
                CupertinoListSection.insetGrouped(
                  header: const Text('DEFAULT WORKFLOW & PRESET'),
                  backgroundColor: bg,
                  children: [
                    Padding(
                      padding: const EdgeInsets.fromLTRB(16, 12, 16, 10),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          HigSegmentedControl<PipeQualityPreset>(
                            groupValue: p.qualityPreset,
                            onValueChanged: (next) => widget.onSavePrefs(
                              p.copyWith(qualityPreset: next),
                            ),
                            children: const {
                              PipeQualityPreset.studio: Padding(
                                padding: EdgeInsets.symmetric(vertical: 6),
                                child: Text(
                                  'Studio',
                                  style: TextStyle(
                                    fontSize: 13.5,
                                    fontWeight: FontWeight.w600,
                                  ),
                                ),
                              ),
                              PipeQualityPreset.balanced: Padding(
                                padding: EdgeInsets.symmetric(vertical: 6),
                                child: Text(
                                  'Balance',
                                  style: TextStyle(
                                    fontSize: 13.5,
                                    fontWeight: FontWeight.w600,
                                  ),
                                ),
                              ),
                              PipeQualityPreset.low: Padding(
                                padding: EdgeInsets.symmetric(vertical: 6),
                                child: Text(
                                  'Low',
                                  style: TextStyle(
                                    fontSize: 13.5,
                                    fontWeight: FontWeight.w600,
                                  ),
                                ),
                              ),
                            },
                          ),
                          const SizedBox(height: 8),
                          Text(
                            p.qualityPreset.subtitle,
                            style: HigTypography.caption(context, color: secCol),
                          ),
                        ],
                      ),
                    ),
                    for (final m in SharePipelineMode.values)
                      CupertinoListTile.notched(
                        onTap: () {
                          HapticFeedback.selectionClick();
                          widget.onSavePrefs(p.copyWith(mode: m));
                        },
                        title: Text(m.label),
                        subtitle: Text(m.subtitle, maxLines: 2),
                        trailing: p.mode == m
                            ? Icon(CupertinoIcons.checkmark_alt, color: blue)
                            : null,
                      ),
                    CupertinoListTile.notched(
                      title: const Text('Target language'),
                      additionalInfo: Text(
                        p.targetLanguage == 'en' ? 'English' : 'Indonesian',
                      ),
                      trailing: const CupertinoListTileChevron(),
                      onTap: () => _pickOption(
                        title: 'Target language',
                        current: p.targetLanguage,
                        options: const {
                          'en': 'English (en)',
                          'id': 'Indonesian (id)',
                        },
                        onSelected: (v) =>
                            widget.onSavePrefs(p.copyWith(targetLanguage: v)),
                      ),
                    ),
                    CupertinoListTile.notched(
                      title: const Text('VSR clean video'),
                      subtitle: const Text(
                        'Remove Bilibili watermarks & burned-in Chinese subs.',
                      ),
                      trailing: CupertinoSwitch(
                        value: vsrEnabled,
                        activeTrackColor: green,
                        onChanged: (v) => widget.onSavePrefs(
                          p.copyWith(removeWatermark: v, removeHardsubs: v),
                        ),
                      ),
                    ),
                    CupertinoListTile.notched(
                      title: const Text('Queue immediately on share'),
                      subtitle: const Text(
                        'Skip confirmation sheet when sharing from Bilibili.',
                      ),
                      trailing: CupertinoSwitch(
                        value: p.autoSubmitOnShare,
                        activeTrackColor: green,
                        onChanged: (v) => widget
                            .onSavePrefs(p.copyWith(autoSubmitOnShare: v)),
                      ),
                    ),
                  ],
                ),

                // 5. Auto-Publish (Preserved)
                CupertinoListSection.insetGrouped(
                  header: const Text('AUTO-PUBLISH'),
                  backgroundColor: bg,
                  children: [
                    if (widget.publishAccounts.isEmpty)
                      CupertinoListTile.notched(
                        title: Text(
                          'No publish accounts enabled on PC',
                          style: TextStyle(color: secCol),
                        ),
                      )
                    else
                      for (final acc in widget.publishAccounts)
                        CupertinoListTile.notched(
                          title: Text(acc.label),
                          subtitle: Text(acc.platform.toUpperCase()),
                          trailing: CupertinoSwitch(
                            value: p.autoPublishAccountIds.contains(acc.id),
                            activeTrackColor: green,
                            onChanged: (checked) {
                              final next =
                                  List<String>.from(p.autoPublishAccountIds);
                              if (checked) {
                                if (!next.contains(acc.id)) next.add(acc.id);
                              } else {
                                next.remove(acc.id);
                              }
                              widget.onSavePrefs(
                                p.copyWith(autoPublishAccountIds: next),
                              );
                            },
                          ),
                        ),
                    Padding(
                      padding: const EdgeInsets.fromLTRB(16, 10, 16, 12),
                      child: Row(
                        children: [
                          Expanded(
                            child: CupertinoTextField(
                              controller: _tagsController,
                              placeholder: 'Hashtags suffix (#Dracin #Drama)',
                              padding: const EdgeInsets.all(11),
                            ),
                          ),
                          const SizedBox(width: 8),
                          HigTapScale(
                            onTap: () {
                              widget.onSavePrefs(
                                p.copyWith(
                                  autoPublishCaptionSuffix:
                                      _tagsController.text.trim(),
                                ),
                              );
                            },
                            child: Container(
                              height: 42,
                              padding:
                                  const EdgeInsets.symmetric(horizontal: 15),
                              alignment: Alignment.center,
                              decoration: BoxDecoration(
                                color: blue,
                                borderRadius: BorderRadius.circular(10),
                              ),
                              child: const Text(
                                'Save',
                                style: TextStyle(
                                  fontSize: 14,
                                  fontWeight: FontWeight.w600,
                                  color: CupertinoColors.white,
                                ),
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),
                  ],
                ),

                // 6. Collapsible Advanced Preset Overrides (tucked away cleanly!)
                CupertinoListSection.insetGrouped(
                  header: const Text('ADVANCED'),
                  footer: Text(
                    p.useCustomPresetOverrides
                        ? 'Custom overrides are active and supersede the selected Quality Preset.'
                        : 'All low-level ASR, TTS, separation, and quality settings are automatically bound by your Quality Preset.',
                  ),
                  backgroundColor: bg,
                  children: [
                    CupertinoListTile.notched(
                      title: const Text('Advanced Preset Overrides'),
                      additionalInfo: Text(
                        p.useCustomPresetOverrides ? 'Custom' : 'Auto',
                      ),
                      trailing: Icon(
                        _showAdvancedOverrides
                            ? CupertinoIcons.chevron_up
                            : CupertinoIcons.chevron_down,
                        size: 16,
                        color: secCol,
                      ),
                      onTap: () {
                        HapticFeedback.selectionClick();
                        setState(
                          () => _showAdvancedOverrides = !_showAdvancedOverrides,
                        );
                      },
                    ),
                    if (_showAdvancedOverrides) ...[
                      CupertinoListTile.notched(
                        title: const Text('Override preset parameters'),
                        subtitle: const Text(
                          'Unlock manual TTS, quality & alignment knobs.',
                        ),
                        trailing: CupertinoSwitch(
                          value: p.useCustomPresetOverrides,
                          activeTrackColor: green,
                          onChanged: (v) => widget.onSavePrefs(
                            p.copyWith(useCustomPresetOverrides: v),
                          ),
                        ),
                      ),
                      CupertinoListTile.notched(
                        title: const Text('Audio track mode'),
                        additionalInfo: Text(p.dubbingAudioModeLabel),
                        trailing: const CupertinoListTileChevron(),
                        onTap: () => _pickOption(
                          title: 'Dubbed audio track',
                          current: p.dubbingAudioMode,
                          options: PipePreferences.dubbingAudioModeOptions,
                          onSelected: (v) => widget
                              .onSavePrefs(p.copyWith(dubbingAudioMode: v)),
                        ),
                      ),
                      CupertinoListTile.notched(
                        title: const Text('Hands-free (No HITL pause)'),
                        trailing: CupertinoSwitch(
                          value: p.dracinBypassHitl,
                          activeTrackColor: green,
                          onChanged: (v) => widget
                              .onSavePrefs(p.copyWith(dracinBypassHitl: v)),
                        ),
                      ),
                      CupertinoListTile.notched(
                        title: const Text('Subtitle format'),
                        additionalInfo: Text(p.hardsubMode.toUpperCase()),
                        trailing: const CupertinoListTileChevron(),
                        onTap: () => _pickOption(
                          title: 'Subtitle format',
                          current: p.hardsubMode,
                          options: const {
                            'id': 'Burned Target MP4',
                            'bilingual': 'Bilingual Burned MP4',
                            'none': 'SRT File Only',
                          },
                          onSelected: (v) =>
                              widget.onSavePrefs(p.copyWith(hardsubMode: v)),
                        ),
                      ),
                      if (p.useCustomPresetOverrides) ...[
                        CupertinoListTile.notched(
                          title: const Text('TTS voice engine'),
                          additionalInfo: Text(p.ttsShortLabel),
                          trailing: const CupertinoListTileChevron(),
                          onTap: () => _pickOption(
                            title: 'TTS voice engine',
                            current: p.ttsModel,
                            options: PipePreferences.ttsModelOptions,
                            onSelected: (v) =>
                                widget.onSavePrefs(p.copyWith(ttsModel: v)),
                          ),
                        ),
                        CupertinoListTile.notched(
                          title: const Text('Download quality'),
                          additionalInfo: Text(p.downloadQuality),
                          trailing: const CupertinoListTileChevron(),
                          onTap: () => _pickOption(
                            title: 'Bilibili quality',
                            current: p.downloadQuality,
                            options: const {
                              'best': 'Best available',
                              '1080': '1080p',
                              '720': '720p (faster for long videos)',
                            },
                            onSelected: (v) => widget
                                .onSavePrefs(p.copyWith(downloadQuality: v)),
                          ),
                        ),
                        CupertinoListTile.notched(
                          title: const Text('Vocal separation (BGM/SFX)'),
                          trailing: CupertinoSwitch(
                            value: p.enableSourceSeparation,
                            activeTrackColor: green,
                            onChanged: (v) => widget.onSavePrefs(
                              p.copyWith(enableSourceSeparation: v),
                            ),
                          ),
                        ),
                        CupertinoListTile.notched(
                          title: const Text('Lip-sync word alignment'),
                          trailing: CupertinoSwitch(
                            value: p.enableAlignment,
                            activeTrackColor: green,
                            onChanged: (v) => widget
                                .onSavePrefs(p.copyWith(enableAlignment: v)),
                          ),
                        ),
                      ],
                    ],
                  ],
                ),
              ]),
            ),
          ),
        ],
      ),
    );
  }
}
