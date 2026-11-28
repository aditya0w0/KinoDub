import 'package:flutter/cupertino.dart';
import 'package:flutter/services.dart';
import '../core/theme/hig_colors.dart';
import '../core/theme/hig_typography.dart';
import '../core/widgets/hig_components.dart';
import '../models/pipe_models.dart';
import '../models/pipe_preferences.dart';
import '../services/social_analytics_repository.dart';
import '../widgets/social_detail_sheet.dart';
import 'home_shell.dart';

/// Tab 3 (Index 2): Apple HIG (iOS 18) Account, Social Views, Voice Cast & Settings.
/// Bottom section hosts Voice Cast, OTA Update, PC Server & Workflow Settings,
/// Dark Mode toggle, and Replay Welcome Intro so the tab bar stays a clean 3 tabs.
class AccountScreen extends StatefulWidget {
  final SocialAnalyticsRepository repository;
  final PipePreferences prefs;
  final List<PublishAccount> publishAccounts;
  final int characterCount;
  final int completedJobCount;
  final bool serverOnline;
  final AppUpdateState updateState;
  final VoidCallback onOpenCast;
  final VoidCallback onOpenSettings;
  final ValueChanged<AppThemeMode> onThemeModeChanged;
  final VoidCallback? onReplayOnboarding;

  const AccountScreen({
    super.key,
    required this.repository,
    required this.prefs,
    required this.publishAccounts,
    required this.characterCount,
    required this.completedJobCount,
    required this.serverOnline,
    required this.updateState,
    required this.onOpenCast,
    required this.onOpenSettings,
    required this.onThemeModeChanged,
    this.onReplayOnboarding,
  });

  @override
  State<AccountScreen> createState() => _AccountScreenState();
}

class _AccountScreenState extends State<AccountScreen> {
  SocialAnalyticsOverview? _overview;
  bool _loading = true;
  bool _syncing = false;

  @override
  void initState() {
    super.initState();
    _load();
  }

  @override
  void didUpdateWidget(covariant AccountScreen oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.publishAccounts.length != widget.publishAccounts.length ||
        oldWidget.completedJobCount != widget.completedJobCount) {
      _load(silent: true);
    }
  }

  Future<void> _load({bool silent = false}) async {
    if (!silent && mounted) setState(() => _loading = true);
    final data = await widget.repository.fetchOverview(
      pcPublishAccounts: widget.publishAccounts,
      completedJobCount: widget.completedJobCount,
    );
    if (!mounted) return;
    setState(() {
      _overview = data;
      _loading = false;
      _syncing = false;
    });
  }

  Future<void> _syncNow() async {
    HapticFeedback.selectionClick();
    setState(() => _syncing = true);
    await Future.delayed(const Duration(milliseconds: 420));
    await _load(silent: true);
  }

  Future<void> _openAccountDetail(SocialAccountAnalytics acc) async {
    final updatedConnected = await showSocialDetailSheet(
      context: context,
      account: acc,
    );
    if (updatedConnected == null ||
        updatedConnected == acc.connected ||
        _overview == null) {
      return;
    }
    setState(() {
      final updated = _overview!.accounts
          .map((a) =>
              a.id == acc.id ? a.copyWith(connected: updatedConnected) : a)
          .toList();
      _overview = SocialAnalyticsOverview(
        accounts: updated,
        availableToConnect: _overview!.availableToConnect,
        totalAutoSubVideos: _overview!.totalAutoSubVideos,
        monthlyDeltaLabel: _overview!.monthlyDeltaLabel,
        isMockData: _overview!.isMockData,
      );
    });
  }

  Future<void> _openAddAccountSheet() async {
    final ov = _overview;
    if (ov == null) return;
    final available = ov.availableToConnect;
    if (available.isEmpty) return;

    final picked = await showHigBottomSheet<SocialAccountAnalytics>(
      context: context,
      maxHeightFraction: 0.55,
      builder: (ctx) {
        final sheetCard = HigColors.resolve(HigColors.sheetCard, ctx);
        final labelCol = HigColors.resolve(HigColors.label, ctx);
        final secCol = HigColors.resolve(HigColors.secondaryLabel, ctx);
        final blue = HigColors.resolve(HigColors.blue, ctx);

        return Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            const HigSheetHeader(
              title: 'Connect Social Account',
              subtitle: 'Track views & publish auto-subbed videos',
              closeLabel: 'Close',
            ),
            Flexible(
              child: SingleChildScrollView(
                padding: const EdgeInsets.fromLTRB(16, 14, 16, 26),
                child: SafeArea(
                  top: false,
                  child: HigInsetCard(
                    backgroundColor: sheetCard,
                    radius: 16,
                    child: Column(
                      children: [
                        for (int i = 0; i < available.length; i++) ...[
                          if (i > 0) const HigSeparator(indent: 66),
                          HigTapScale(
                            onTap: () => Navigator.of(ctx).pop(available[i]),
                            child: Padding(
                              padding: const EdgeInsets.symmetric(
                                horizontal: 14,
                                vertical: 12,
                              ),
                              child: Row(
                                children: [
                                  Container(
                                    width: 40,
                                    height: 40,
                                    alignment: Alignment.center,
                                    decoration: BoxDecoration(
                                      color: available[i].brandColor,
                                      borderRadius: BorderRadius.circular(11),
                                    ),
                                    child: Text(
                                      available[i].iconGlyph,
                                      style: const TextStyle(
                                        fontSize: 18,
                                        fontWeight: FontWeight.w800,
                                        color: CupertinoColors.white,
                                      ),
                                    ),
                                  ),
                                  const SizedBox(width: 12),
                                  Expanded(
                                    child: Column(
                                      crossAxisAlignment:
                                          CrossAxisAlignment.start,
                                      children: [
                                        Text(
                                          available[i].platform,
                                          style: HigTypography.subhead(
                                            ctx,
                                            color: labelCol,
                                            fontWeight: FontWeight.w600,
                                          ),
                                        ),
                                        Text(
                                          available[i].handle,
                                          style: HigTypography.caption(
                                            ctx,
                                            color: secCol,
                                          ),
                                        ),
                                      ],
                                    ),
                                  ),
                                  Text(
                                    'Connect',
                                    style: TextStyle(
                                      fontSize: 14,
                                      fontWeight: FontWeight.w600,
                                      color: blue,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                          ),
                        ],
                      ],
                    ),
                  ),
                ),
              ),
            ),
          ],
        );
      },
    );

    if (picked == null || !mounted) return;
    HapticFeedback.mediumImpact();
    setState(() {
      _overview = SocialAnalyticsOverview(
        accounts: [...ov.accounts, picked.copyWith(connected: true)],
        availableToConnect:
            ov.availableToConnect.where((a) => a.id != picked.id).toList(),
        totalAutoSubVideos: ov.totalAutoSubVideos,
        monthlyDeltaLabel: ov.monthlyDeltaLabel,
        isMockData: ov.isMockData,
      );
    });
  }

  @override
  Widget build(BuildContext context) {
    final bg = HigColors.resolve(HigColors.groupedBackground, context);
    final labelCol = HigColors.resolve(HigColors.label, context);
    final secCol = HigColors.resolve(HigColors.secondaryLabel, context);
    final tertCol = HigColors.resolve(HigColors.tertiaryLabel, context);
    final blue = HigColors.resolve(HigColors.blue, context);
    final blueTint = HigColors.resolve(HigColors.blueTint, context);
    final indigo = HigColors.resolve(HigColors.indigo, context);
    final indigoTint = HigColors.resolve(HigColors.indigoTint, context);
    final green = HigColors.resolve(HigColors.green, context);
    final greenTint = HigColors.resolve(HigColors.greenTint, context);
    final orange = HigColors.resolve(HigColors.orange, context);
    final orangeTint = HigColors.resolve(HigColors.orangeTint, context);

    final isDarkActive =
        CupertinoTheme.brightnessOf(context) == Brightness.dark;
    final ov = _overview;
    final u = widget.updateState;

    return CupertinoPageScaffold(
      backgroundColor: bg,
      child: CustomScrollView(
        physics: const BouncingScrollPhysics(
          parent: AlwaysScrollableScrollPhysics(),
        ),
        slivers: [
          CupertinoSliverRefreshControl(onRefresh: _syncNow),
          SliverPadding(
            padding: EdgeInsets.fromLTRB(
              16,
              MediaQuery.of(context).padding.top + 14,
              16,
              114,
            ),
            sliver: SliverList(
              delegate: SliverChildListDelegate([
                // 1. Clean Large Title Header (matches reference)
                Padding(
                  padding: const EdgeInsets.only(bottom: 16, left: 2, right: 2),
                  child: Row(
                    crossAxisAlignment: CrossAxisAlignment.end,
                    children: [
                      Text(
                        'Account',
                        style: HigTypography.largeTitle(
                          context,
                          color: labelCol,
                        ),
                      ),
                      const Spacer(),
                      CupertinoButton(
                        padding: const EdgeInsets.only(bottom: 4),
                        minimumSize: const Size(36, 32),
                        onPressed: _syncing ? null : _syncNow,
                        child: _syncing
                            ? const CupertinoActivityIndicator(radius: 8)
                            : Row(
                                mainAxisSize: MainAxisSize.min,
                                children: [
                                  Icon(
                                    CupertinoIcons.arrow_2_circlepath,
                                    size: 15,
                                    color: blue,
                                  ),
                                  const SizedBox(width: 4),
                                  Text(
                                    'Sync',
                                    style: TextStyle(
                                      fontSize: 15,
                                      fontWeight: FontWeight.w600,
                                      color: blue,
                                    ),
                                  ),
                                ],
                              ),
                      ),
                    ],
                  ),
                ),

                // 2. Creator Profile Card
                HigInsetCard(
                  radius: 18,
                  padding: const EdgeInsets.all(15),
                  child: Row(
                    children: [
                      Container(
                        width: 54,
                        height: 54,
                        alignment: Alignment.center,
                        decoration: BoxDecoration(
                          shape: BoxShape.circle,
                          gradient: LinearGradient(
                            begin: Alignment.topLeft,
                            end: Alignment.bottomRight,
                            colors: [blue, indigo],
                          ),
                        ),
                        child: const Text(
                          'PS',
                          style: TextStyle(
                            fontSize: 19,
                            fontWeight: FontWeight.w700,
                            color: CupertinoColors.white,
                          ),
                        ),
                      ),
                      const SizedBox(width: 14),
                      Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Row(
                              children: [
                                Flexible(
                                  child: Text(
                                    'Pipe Creator',
                                    maxLines: 1,
                                    overflow: TextOverflow.ellipsis,
                                    style: HigTypography.headline(
                                      context,
                                      color: labelCol,
                                    ),
                                  ),
                                ),
                                const SizedBox(width: 7),
                                HigPillBadge(
                                  label: 'Studio Pro',
                                  foreground: orange,
                                  background: orangeTint,
                                  fontSize: 10,
                                  padding: const EdgeInsets.symmetric(
                                    horizontal: 7,
                                    vertical: 2.5,
                                  ),
                                ),
                              ],
                            ),
                            const SizedBox(height: 3),
                            Text(
                              widget.serverOnline
                                  ? 'PC GPU Online · ${widget.prefs.qualityPreset.label} Preset'
                                  : 'Offline Mode · ${widget.prefs.qualityPreset.label} Preset',
                              style: HigTypography.caption(
                                context,
                                color: secCol,
                              ),
                            ),
                          ],
                        ),
                      ),
                    ],
                  ),
                ),
                const SizedBox(height: 14),

                if (_loading || ov == null)
                  const Padding(
                    padding: EdgeInsets.symmetric(vertical: 40),
                    child: Center(child: CupertinoActivityIndicator(radius: 13)),
                  )
                else ...[
                  // 3. Aggregated Summary Metrics Row
                  Row(
                    children: [
                      Expanded(
                        child: HigInsetCard(
                          radius: 16,
                          padding: const EdgeInsets.all(14),
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text(
                                'TOTAL VIEWS',
                                style: HigTypography.caption2(
                                  context,
                                  color: secCol,
                                  fontWeight: FontWeight.w700,
                                ).copyWith(letterSpacing: 0.4),
                              ),
                              const SizedBox(height: 4),
                              Text(
                                SocialAccountAnalytics.formatViews(
                                  ov.connectedTotalViews,
                                ),
                                style: HigTypography.title2(
                                  context,
                                  color: blue,
                                  tabular: true,
                                ),
                              ),
                              const SizedBox(height: 3),
                              Text(
                                '▲ ${ov.monthlyDeltaLabel}',
                                style: HigTypography.caption2(
                                  context,
                                  color: green,
                                  fontWeight: FontWeight.w700,
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                      const SizedBox(width: 10),
                      Expanded(
                        child: HigInsetCard(
                          radius: 16,
                          padding: const EdgeInsets.all(14),
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text(
                                'AUTO-SUB VIDEOS',
                                style: HigTypography.caption2(
                                  context,
                                  color: secCol,
                                  fontWeight: FontWeight.w700,
                                ).copyWith(letterSpacing: 0.4),
                              ),
                              const SizedBox(height: 4),
                              Text(
                                '${ov.totalAutoSubVideos}',
                                style: HigTypography.title2(
                                  context,
                                  color: labelCol,
                                  tabular: true,
                                ),
                              ),
                              const SizedBox(height: 3),
                              Text(
                                '${ov.connectedCount} platforms linked',
                                style: HigTypography.caption2(
                                  context,
                                  color: secCol,
                                  fontWeight: FontWeight.w500,
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 18),

                  // 4. Connected Accounts & Views
                  Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 2),
                    child: Row(
                      children: [
                        Text(
                          'CONNECTED ACCOUNTS & VIEWS',
                          style: HigTypography.caption2(
                            context,
                            color: secCol,
                            fontWeight: FontWeight.w700,
                          ).copyWith(letterSpacing: 0.4),
                        ),
                        const Spacer(),
                        Text(
                          'Tap for details',
                          style: HigTypography.caption2(
                            context,
                            color: secCol,
                          ),
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(height: 8),

                  HigInsetCard(
                    radius: 16,
                    child: Column(
                      children: [
                        for (int i = 0; i < ov.accounts.length; i++) ...[
                          if (i > 0) const HigSeparator(indent: 66),
                          _SocialAccountRow(
                            account: ov.accounts[i],
                            onTap: () => _openAccountDetail(ov.accounts[i]),
                          ),
                        ],
                      ],
                    ),
                  ),
                  const SizedBox(height: 12),

                  if (ov.availableToConnect.isNotEmpty) ...[
                    HigTapScale(
                      onTap: _openAddAccountSheet,
                      child: HigInsetCard(
                        radius: 14,
                        padding: const EdgeInsets.symmetric(vertical: 13),
                        child: Row(
                          mainAxisAlignment: MainAxisAlignment.center,
                          children: [
                            Icon(
                              CupertinoIcons.plus_circle_fill,
                              size: 18,
                              color: blue,
                            ),
                            const SizedBox(width: 8),
                            Text(
                              'Connect Social Account',
                              style: TextStyle(
                                fontSize: 15,
                                fontWeight: FontWeight.w600,
                                color: blue,
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),
                    const SizedBox(height: 20),
                  ],

                  // 5. STUDIO & SETTINGS (Bottom section in Account — hosts Cast + Settings!)
                  Padding(
                    padding: const EdgeInsets.only(left: 4, bottom: 8),
                    child: Text(
                      'SETTINGS & VOICE CAST',
                      style: HigTypography.caption2(
                        context,
                        color: secCol,
                        fontWeight: FontWeight.w700,
                      ).copyWith(letterSpacing: 0.4),
                    ),
                  ),
                  HigInsetCard(
                    radius: 16,
                    child: Column(
                      children: [
                        // Voice Cast Registry
                        _AccountNavRow(
                          icon: CupertinoIcons.person_2_fill,
                          iconColor: indigo,
                          iconBg: indigoTint,
                          title: 'Voice Cast Registry',
                          trailingLabel: '${widget.characterCount} voices',
                          onTap: widget.onOpenCast,
                        ),
                        const HigSeparator(indent: 58),
                        // App Update (OTA from PC)
                        _AccountNavRow(
                          icon: CupertinoIcons.arrow_down_circle_fill,
                          iconColor: u.hasUpdate ? blue : green,
                          iconBg: u.hasUpdate ? blueTint : greenTint,
                          title: 'App Update (OTA from PC)',
                          trailingBadge: u.hasUpdate
                              ? HigPillBadge(
                                  label: 'v${u.remoteRelease!.version}',
                                  foreground: CupertinoColors.white,
                                  background: blue,
                                  fontSize: 10.5,
                                  padding: const EdgeInsets.symmetric(
                                    horizontal: 8,
                                    vertical: 3,
                                  ),
                                )
                              : null,
                          trailingLabel: u.hasUpdate
                              ? null
                              : 'v${u.localVersion.versionName}',
                          onTap: widget.onOpenSettings,
                        ),
                        const HigSeparator(indent: 58),
                        // PC Server & Pipeline Settings
                        _AccountNavRow(
                          icon: CupertinoIcons.gear_alt_fill,
                          iconColor: blue,
                          iconBg: blueTint,
                          title: 'PC Server & Workflow Settings',
                          trailingLabel: widget.serverOnline ? 'Online' : 'Offline',
                          trailingColor: widget.serverOnline ? green : secCol,
                          onTap: widget.onOpenSettings,
                        ),
                        const HigSeparator(indent: 58),
                        // Quick Dark Mode Switch (matches reference)
                        Padding(
                          padding: const EdgeInsets.symmetric(
                            horizontal: 14,
                            vertical: 9,
                          ),
                          child: Row(
                            children: [
                              Container(
                                width: 32,
                                height: 32,
                                decoration: BoxDecoration(
                                  color: HigColors.resolve(
                                    HigColors.fillQuaternary,
                                    context,
                                  ),
                                  borderRadius: BorderRadius.circular(9),
                                ),
                                child: Icon(
                                  isDarkActive
                                      ? CupertinoIcons.moon_fill
                                      : CupertinoIcons.sun_max_fill,
                                  size: 16,
                                  color: labelCol,
                                ),
                              ),
                              const SizedBox(width: 12),
                              Expanded(
                                child: Text(
                                  'Dark Mode',
                                  style: HigTypography.subhead(
                                    context,
                                    color: labelCol,
                                  ),
                                ),
                              ),
                              CupertinoSwitch(
                                value: isDarkActive,
                                activeTrackColor: green,
                                onChanged: (dark) {
                                  HapticFeedback.selectionClick();
                                  widget.onThemeModeChanged(
                                    dark
                                        ? AppThemeMode.dark
                                        : AppThemeMode.light,
                                  );
                                },
                              ),
                            ],
                          ),
                        ),
                        if (widget.onReplayOnboarding != null) ...[
                          const HigSeparator(indent: 58),
                          _AccountNavRow(
                            icon: CupertinoIcons.sparkles,
                            iconColor: orange,
                            iconBg: orangeTint,
                            title: 'Replay Welcome Intro',
                            onTap: widget.onReplayOnboarding!,
                          ),
                        ],
                      ],
                    ),
                  ),

                  if (ov.isMockData) ...[
                    const SizedBox(height: 12),
                    Padding(
                      padding: const EdgeInsets.symmetric(horizontal: 6),
                      child: Text(
                        'Social view stats use MockSocialAnalyticsRepository — swap in live Facebook/YouTube insights in one line when backend endpoints are enabled.',
                        style: HigTypography.caption2(context, color: tertCol),
                      ),
                    ),
                  ],
                ],
              ]),
            ),
          ),
        ],
      ),
    );
  }
}

class _AccountNavRow extends StatelessWidget {
  final IconData icon;
  final Color iconColor;
  final Color iconBg;
  final String title;
  final String? trailingLabel;
  final Color? trailingColor;
  final Widget? trailingBadge;
  final VoidCallback onTap;

  const _AccountNavRow({
    required this.icon,
    required this.iconColor,
    required this.iconBg,
    required this.title,
    required this.onTap,
    this.trailingLabel,
    this.trailingColor,
    this.trailingBadge,
  });

  @override
  Widget build(BuildContext context) {
    final labelCol = HigColors.resolve(HigColors.label, context);
    final secCol = HigColors.resolve(HigColors.secondaryLabel, context);
    final tertCol = HigColors.resolve(HigColors.tertiaryLabel, context);

    return HigTapScale(
      onTap: onTap,
      pressedScale: 0.985,
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 11),
        child: Row(
          children: [
            Container(
              width: 32,
              height: 32,
              decoration: BoxDecoration(
                color: iconBg,
                borderRadius: BorderRadius.circular(9),
              ),
              child: Icon(icon, size: 16, color: iconColor),
            ),
            const SizedBox(width: 12),
            Expanded(
              child: Text(
                title,
                style: HigTypography.subhead(context, color: labelCol),
              ),
            ),
            if (trailingBadge != null) ...[
              trailingBadge!,
              const SizedBox(width: 6),
            ] else if (trailingLabel != null) ...[
              Text(
                trailingLabel!,
                style: HigTypography.footnote(
                  context,
                  color: trailingColor ?? secCol,
                  fontWeight: FontWeight.w500,
                ),
              ),
              const SizedBox(width: 6),
            ],
            Icon(CupertinoIcons.chevron_right, size: 15, color: tertCol),
          ],
        ),
      ),
    );
  }
}

class _SocialAccountRow extends StatelessWidget {
  final SocialAccountAnalytics account;
  final VoidCallback onTap;

  const _SocialAccountRow({required this.account, required this.onTap});

  @override
  Widget build(BuildContext context) {
    final labelCol = HigColors.resolve(HigColors.label, context);
    final secCol = HigColors.resolve(HigColors.secondaryLabel, context);
    final tertCol = HigColors.resolve(HigColors.tertiaryLabel, context);
    final blue = HigColors.resolve(HigColors.blue, context);
    final green = HigColors.resolve(HigColors.green, context);

    return HigTapScale(
      onTap: onTap,
      pressedScale: 0.985,
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
        child: Row(
          children: [
            Container(
              width: 42,
              height: 42,
              alignment: Alignment.center,
              decoration: BoxDecoration(
                color: account.brandColor,
                borderRadius: BorderRadius.circular(12),
              ),
              child: account.iconData != null
                  ? Icon(
                      account.iconData,
                      size: 19,
                      color: CupertinoColors.white,
                    )
                  : Text(
                      account.iconGlyph,
                      style: const TextStyle(
                        fontSize: 19,
                        fontWeight: FontWeight.w800,
                        color: CupertinoColors.white,
                      ),
                    ),
            ),
            const SizedBox(width: 12),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    account.name,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: HigTypography.subhead(
                      context,
                      color: labelCol,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                  const SizedBox(height: 2),
                  Text(
                    '${account.platform} · ${account.connected ? account.followersLabel : 'Paused'}',
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: HigTypography.caption(context, color: secCol),
                  ),
                ],
              ),
            ),
            const SizedBox(width: 8),
            Column(
              crossAxisAlignment: CrossAxisAlignment.end,
              children: [
                Text(
                  account.formattedViews,
                  style: HigTypography.subhead(
                    context,
                    color: account.connected ? blue : secCol,
                    fontWeight: FontWeight.w700,
                  ).copyWith(fontFeatures: HigTypography.tabularFeatures),
                ),
                Text(
                  account.monthlyGrowth,
                  style: HigTypography.caption2(
                    context,
                    color: account.connected ? green : tertCol,
                    fontWeight: FontWeight.w700,
                    tabular: true,
                  ),
                ),
              ],
            ),
            const SizedBox(width: 6),
            Icon(CupertinoIcons.chevron_right, size: 15, color: tertCol),
          ],
        ),
      ),
    );
  }
}
