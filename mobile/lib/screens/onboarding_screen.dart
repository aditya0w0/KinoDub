import 'dart:math' as math;
import 'package:flutter/cupertino.dart';
import 'package:flutter/services.dart';
import '../core/theme/hig_colors.dart';
import '../core/theme/hig_typography.dart';
import '../core/widgets/hig_components.dart';

/// 4-Step Apple HIG (iOS 18) Welcome Intro matching `docs/subflow_ios_mockup.html`.
class OnboardingScreen extends StatefulWidget {
  final VoidCallback onComplete;

  const OnboardingScreen({super.key, required this.onComplete});

  @override
  State<OnboardingScreen> createState() => _OnboardingScreenState();
}

class _OnboardingScreenState extends State<OnboardingScreen>
    with SingleTickerProviderStateMixin {
  final PageController _pageController = PageController();
  late final AnimationController _animController;
  int _page = 0;

  static const int _pageCount = 4;

  @override
  void initState() {
    super.initState();
    _animController = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 2400),
    )..repeat();
  }

  @override
  void dispose() {
    _animController.dispose();
    _pageController.dispose();
    super.dispose();
  }

  void _goToPage(int index) {
    final target = index.clamp(0, _pageCount - 1);
    HapticFeedback.selectionClick();
    _pageController.animateToPage(
      target,
      duration: const Duration(milliseconds: 360),
      curve: Curves.easeOutCubic,
    );
  }

  void _handleNext() {
    if (_page < _pageCount - 1) {
      _goToPage(_page + 1);
    } else {
      HapticFeedback.mediumImpact();
      widget.onComplete();
    }
  }

  @override
  Widget build(BuildContext context) {
    final bg = HigColors.resolve(HigColors.background, context);
    final blue = HigColors.resolve(HigColors.blue, context);
    final indigo = HigColors.resolve(HigColors.indigo, context);
    final label = HigColors.resolve(HigColors.label, context);
    final secondary = HigColors.resolve(HigColors.secondaryLabel, context);
    final dotInactive = HigColors.resolve(HigColors.fillSecondary, context);

    return CupertinoPageScaffold(
      backgroundColor: bg,
      child: SafeArea(
        child: Padding(
          padding: const EdgeInsets.fromLTRB(24, 10, 24, 20),
          child: Column(
            children: [
              // Top Brand + Skip Row
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  Row(
                    children: [
                      Container(
                        width: 28,
                        height: 28,
                        alignment: Alignment.center,
                        decoration: BoxDecoration(
                          borderRadius: BorderRadius.circular(8),
                          gradient: LinearGradient(
                            begin: Alignment.topLeft,
                            end: Alignment.bottomRight,
                            colors: [blue, indigo],
                          ),
                        ),
                        child: const Icon(
                          CupertinoIcons.waveform_path_ecg,
                          size: 16,
                          color: CupertinoColors.white,
                        ),
                      ),
                      const SizedBox(width: 8),
                      Text(
                        'Pipe Studio',
                        style: HigTypography.subhead(
                          context,
                          color: label,
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                    ],
                  ),
                  CupertinoButton(
                    padding:
                        const EdgeInsets.symmetric(horizontal: 8, vertical: 6),
                    minimumSize: const Size(40, 36),
                    onPressed: () {
                      HapticFeedback.selectionClick();
                      widget.onComplete();
                    },
                    child: Text(
                      'Skip',
                      style: TextStyle(
                        fontSize: 15,
                        fontWeight: FontWeight.w500,
                        color: blue,
                      ),
                    ),
                  ),
                ],
              ),

              // Swipeable 4-Slide Carousel
              Expanded(
                child: PageView(
                  controller: _pageController,
                  physics: const BouncingScrollPhysics(),
                  onPageChanged: (idx) {
                    if (idx != _page) {
                      HapticFeedback.selectionClick();
                      setState(() => _page = idx);
                    }
                  },
                  children: [
                    _OnboardingSlide(
                      title: 'Auto-Sub & Clean Video',
                      description:
                          'Pick a local video or paste any Bilibili link. Your PC GPU generates synced subtitles and cleans burned-in overlays in one pass.',
                      hero: _Slide1Hero(anim: _animController),
                      secondaryColor: secondary,
                    ),
                    _OnboardingSlide(
                      title: 'Translate & AI Dubbing',
                      description:
                          'Switch between clean subtitles or expressive multi-speaker Qwen3-TTS dubbing while preserving original BGM and SFX.',
                      hero: _Slide2Hero(anim: _animController),
                      secondaryColor: secondary,
                    ),
                    _OnboardingSlide(
                      title: 'One-Tap Quality Presets',
                      description:
                          'Choose Studio, Balance, or Low. Every technical model, separation, and audio mastering parameter binds automatically.',
                      hero: const _Slide3Hero(),
                      secondaryColor: secondary,
                    ),
                    _OnboardingSlide(
                      title: 'Track Views & Accounts',
                      description:
                          'Connect your Facebook Page, YouTube, and TikTok accounts to monitor publishing and track video performance from one place.',
                      hero: const _Slide4Hero(),
                      secondaryColor: secondary,
                    ),
                  ],
                ),
              ),

              const SizedBox(height: 16),

              // Animated iOS UIPageControl Dots
              Row(
                mainAxisAlignment: MainAxisAlignment.center,
                children: List.generate(_pageCount, (idx) {
                  final active = idx == _page;
                  return GestureDetector(
                    onTap: () => _goToPage(idx),
                    behavior: HitTestBehavior.opaque,
                    child: Padding(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 4,
                        vertical: 8,
                      ),
                      child: AnimatedContainer(
                        duration: const Duration(milliseconds: 260),
                        curve: Curves.easeOutCubic,
                        width: active ? 24 : 8,
                        height: 8,
                        decoration: BoxDecoration(
                          color: active ? blue : dotInactive,
                          borderRadius: BorderRadius.circular(999),
                        ),
                      ),
                    ),
                  );
                }),
              ),

              const SizedBox(height: 14),

              // Primary HIG CTA
              HigPrimaryButton(
                label: _page == _pageCount - 1 ? 'Get Started' : 'Continue',
                onPressed: _handleNext,
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _OnboardingSlide extends StatelessWidget {
  final String title;
  final String description;
  final Widget hero;
  final Color secondaryColor;

  const _OnboardingSlide({
    required this.title,
    required this.description,
    required this.hero,
    required this.secondaryColor,
  });

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 2),
      child: Column(
        mainAxisAlignment: MainAxisAlignment.center,
        children: [
          hero,
          const SizedBox(height: 28),
          Text(
            title,
            textAlign: TextAlign.center,
            style: HigTypography.title2(context),
          ),
          const SizedBox(height: 10),
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 8),
            child: Text(
              description,
              textAlign: TextAlign.center,
              style: HigTypography.subhead(context, color: secondaryColor),
            ),
          ),
        ],
      ),
    );
  }
}

class _HeroFrame extends StatelessWidget {
  final List<Color> gradientColors;
  final String badgeLabel;
  final Color badgeColor;
  final String trailingMeta;
  final Color? trailingMetaColor;
  final Widget child;
  final String footer;

  const _HeroFrame({
    required this.gradientColors,
    required this.badgeLabel,
    required this.badgeColor,
    required this.trailingMeta,
    this.trailingMetaColor,
    required this.child,
    required this.footer,
  });

  @override
  Widget build(BuildContext context) {
    final sep = HigColors.resolve(HigColors.separator, context);
    final secondary = HigColors.resolve(HigColors.secondaryLabel, context);

    return Container(
      width: double.infinity,
      height: 288,
      padding: const EdgeInsets.all(18),
      decoration: BoxDecoration(
        borderRadius: BorderRadius.circular(28),
        gradient: LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: gradientColors,
        ),
        border: Border.all(color: sep.withValues(alpha: 0.5), width: 0.7),
      ),
      child: Column(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              HigPillBadge(
                label: badgeLabel,
                foreground: CupertinoColors.white,
                background: badgeColor,
              ),
              Text(
                trailingMeta,
                style: HigTypography.caption2(
                  context,
                  color: trailingMetaColor ?? secondary,
                ),
              ),
            ],
          ),
          Expanded(child: Center(child: child)),
          Text(
            footer,
            textAlign: TextAlign.center,
            style: HigTypography.caption2(
              context,
              color: secondary,
              fontWeight: FontWeight.w500,
            ),
          ),
        ],
      ),
    );
  }
}

class _Slide1Hero extends StatelessWidget {
  final Animation<double> anim;

  const _Slide1Hero({required this.anim});

  @override
  Widget build(BuildContext context) {
    final blue = HigColors.resolve(HigColors.blue, context);
    final indigo = HigColors.resolve(HigColors.indigo, context);

    return _HeroFrame(
      gradientColors: [
        blue.withValues(alpha: 0.14),
        indigo.withValues(alpha: 0.16),
      ],
      badgeLabel: 'AI Auto-Sub + VSR',
      badgeColor: blue,
      trailingMeta: 'GPU Accelerated',
      footer: 'Local File  •  Bilibili URL  •  Batch Queue',
      child: AnimatedBuilder(
        animation: anim,
        builder: (context, _) {
          final dy = math.sin(anim.value * math.pi * 2) * 4.5;
          return Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Transform.translate(
                offset: Offset(0, dy),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Container(
                      width: 68,
                      height: 68,
                      decoration: BoxDecoration(
                        borderRadius: BorderRadius.circular(18),
                        gradient: LinearGradient(
                          begin: Alignment.topLeft,
                          end: Alignment.bottomRight,
                          colors: [blue, HigColors.teal],
                        ),
                      ),
                      child: const Icon(
                        CupertinoIcons.play_fill,
                        size: 30,
                        color: CupertinoColors.white,
                      ),
                    ),
                    const SizedBox(height: 12),
                    Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 14,
                        vertical: 8,
                      ),
                      decoration: BoxDecoration(
                        color: const Color(0xD9000000),
                        borderRadius: BorderRadius.circular(10),
                      ),
                      child: const Text(
                        '"Synced captions & clean video in one tap!"',
                        textAlign: TextAlign.center,
                        style: TextStyle(
                          fontSize: 12,
                          fontWeight: FontWeight.w700,
                          color: Color(0xFFFDE047),
                        ),
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 12),
              Row(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.end,
                children: List.generate(5, (i) {
                  final phase = (anim.value * math.pi * 2) + i * 0.9;
                  final h = 10.0 + ((math.sin(phase) + 1) / 2) * 16.0;
                  return Container(
                    width: 5,
                    height: h,
                    margin: const EdgeInsets.symmetric(horizontal: 2.5),
                    decoration: BoxDecoration(
                      color: i.isEven ? blue : indigo,
                      borderRadius: BorderRadius.circular(999),
                    ),
                  );
                }),
              ),
            ],
          );
        },
      ),
    );
  }
}

class _Slide2Hero extends StatelessWidget {
  final Animation<double> anim;

  const _Slide2Hero({required this.anim});

  @override
  Widget build(BuildContext context) {
    final indigo = HigColors.resolve(HigColors.indigo, context);
    final surface = HigColors.resolve(HigColors.secondaryBackground, context);
    final label = HigColors.resolve(HigColors.label, context);

    return _HeroFrame(
      gradientColors: [
        indigo.withValues(alpha: 0.16),
        HigColors.purple.withValues(alpha: 0.15),
      ],
      badgeLabel: 'Translate & DUB',
      badgeColor: indigo,
      trailingMeta: 'Qwen3-TTS 1.7B',
      footer: 'Expressive acting + vocal-free BGM & SFX',
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              _LangChip(text: 'ZH Source', bg: surface, fg: label),
              Padding(
                padding: const EdgeInsets.symmetric(horizontal: 10),
                child: Container(
                  width: 30,
                  height: 30,
                  decoration: BoxDecoration(
                    color: indigo,
                    shape: BoxShape.circle,
                  ),
                  child: const Icon(
                    CupertinoIcons.arrow_right,
                    size: 15,
                    color: CupertinoColors.white,
                  ),
                ),
              ),
              _LangChip(text: 'EN / ID Dub', bg: surface, fg: label),
            ],
          ),
          const SizedBox(height: 16),
          AnimatedBuilder(
            animation: anim,
            builder: (context, _) {
              final pulse = 0.94 + (math.sin(anim.value * math.pi * 2) * 0.08);
              return Stack(
                alignment: Alignment.center,
                children: [
                  Transform.scale(
                    scale: pulse + 0.24,
                    child: Container(
                      width: 58,
                      height: 58,
                      decoration: BoxDecoration(
                        shape: BoxShape.circle,
                        color: indigo.withValues(alpha: 0.18),
                      ),
                    ),
                  ),
                  Container(
                    width: 54,
                    height: 54,
                    decoration: BoxDecoration(
                      shape: BoxShape.circle,
                      gradient: LinearGradient(
                        colors: [indigo, HigColors.purple],
                      ),
                    ),
                    child: const Icon(
                      CupertinoIcons.mic_fill,
                      size: 24,
                      color: CupertinoColors.white,
                    ),
                  ),
                ],
              );
            },
          ),
          const SizedBox(height: 14),
          Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              HigPillBadge(
                label: 'Subs Auto',
                foreground: label,
                background: surface,
                icon: CupertinoIcons.captions_bubble,
              ),
              const SizedBox(width: 8),
              HigPillBadge(
                label: 'Dracin Dub',
                foreground: CupertinoColors.white,
                background: indigo,
                icon: CupertinoIcons.waveform,
              ),
            ],
          ),
        ],
      ),
    );
  }
}

class _LangChip extends StatelessWidget {
  final String text;
  final Color bg;
  final Color fg;

  const _LangChip({required this.text, required this.bg, required this.fg});

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
      decoration: BoxDecoration(
        color: bg,
        borderRadius: BorderRadius.circular(14),
      ),
      child: Text(
        text,
        style: TextStyle(
          fontSize: 12,
          fontWeight: FontWeight.w700,
          color: fg,
        ),
      ),
    );
  }
}

class _Slide3Hero extends StatelessWidget {
  const _Slide3Hero();

  @override
  Widget build(BuildContext context) {
    final orange = HigColors.resolve(HigColors.orange, context);
    final red = HigColors.resolve(HigColors.red, context);
    final blue = HigColors.resolve(HigColors.blue, context);
    final green = HigColors.resolve(HigColors.green, context);

    return _HeroFrame(
      gradientColors: [
        orange.withValues(alpha: 0.14),
        red.withValues(alpha: 0.10),
      ],
      badgeLabel: 'Quality Presets',
      badgeColor: orange,
      trailingMeta: '1-Tap Config',
      footer: 'Fine-tune advanced overrides anytime in Settings',
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          _PresetPreviewTile(
            icon: CupertinoIcons.mic_fill,
            iconColor: blue,
            title: 'Studio',
            subtitle: 'Acting TTS, lip-sync align & clean vocal focus',
            tag: 'PRO',
            highlighted: true,
          ),
          const SizedBox(height: 8),
          _PresetPreviewTile(
            icon: CupertinoIcons.slider_horizontal_3,
            iconColor: green,
            title: 'Balance',
            subtitle: 'Natural dubbing & BGM/SFX mix for daily uploads',
            tag: 'Auto',
            highlighted: false,
          ),
          const SizedBox(height: 8),
          _PresetPreviewTile(
            icon: CupertinoIcons.bolt_fill,
            iconColor: orange,
            title: 'Low',
            subtitle: 'Fast 0.6B draft pass for quick previews',
            tag: 'Fast',
            highlighted: false,
          ),
        ],
      ),
    );
  }
}

class _PresetPreviewTile extends StatelessWidget {
  final IconData icon;
  final Color iconColor;
  final String title;
  final String subtitle;
  final String tag;
  final bool highlighted;

  const _PresetPreviewTile({
    required this.icon,
    required this.iconColor,
    required this.title,
    required this.subtitle,
    required this.tag,
    required this.highlighted,
  });

  @override
  Widget build(BuildContext context) {
    final surface = HigColors.resolve(HigColors.secondaryBackground, context);
    final blue = HigColors.resolve(HigColors.blue, context);
    final label = HigColors.resolve(HigColors.label, context);
    final secondary = HigColors.resolve(HigColors.secondaryLabel, context);

    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 9),
      decoration: BoxDecoration(
        color: surface,
        borderRadius: BorderRadius.circular(14),
        border: highlighted ? Border.all(color: blue, width: 1.4) : null,
      ),
      child: Row(
        children: [
          Icon(icon, size: 17, color: iconColor),
          const SizedBox(width: 10),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  title,
                  style: TextStyle(
                    fontSize: 13,
                    fontWeight: FontWeight.w700,
                    color: label,
                  ),
                ),
                Text(
                  subtitle,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(fontSize: 11, color: secondary),
                ),
              ],
            ),
          ),
          const SizedBox(width: 8),
          Text(
            tag,
            style: TextStyle(
              fontSize: 11,
              fontWeight: FontWeight.w700,
              color: highlighted ? blue : secondary,
            ),
          ),
        ],
      ),
    );
  }
}

class _Slide4Hero extends StatelessWidget {
  const _Slide4Hero();

  @override
  Widget build(BuildContext context) {
    final green = HigColors.resolve(HigColors.green, context);
    final blue = HigColors.resolve(HigColors.blue, context);
    final surface = HigColors.resolve(HigColors.secondaryBackground, context);
    final label = HigColors.resolve(HigColors.label, context);
    final secondary = HigColors.resolve(HigColors.secondaryLabel, context);

    return _HeroFrame(
      gradientColors: [
        green.withValues(alpha: 0.14),
        blue.withValues(alpha: 0.14),
      ],
      badgeLabel: 'Creator Analytics',
      badgeColor: green,
      trailingMeta: '● Live Sync',
      trailingMetaColor: green,
      footer: 'Monitor all connected channels in one dashboard',
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Container(
            padding: const EdgeInsets.all(12),
            decoration: BoxDecoration(
              color: surface,
              borderRadius: BorderRadius.circular(16),
            ),
            child: Row(
              children: [
                Container(
                  width: 38,
                  height: 38,
                  alignment: Alignment.center,
                  decoration: BoxDecoration(
                    color: HigColors.facebookBlue,
                    borderRadius: BorderRadius.circular(11),
                  ),
                  child: const Text(
                    'f',
                    style: TextStyle(
                      fontSize: 20,
                      fontWeight: FontWeight.w800,
                      color: CupertinoColors.white,
                    ),
                  ),
                ),
                const SizedBox(width: 10),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        'Facebook Page',
                        style: TextStyle(
                          fontSize: 13,
                          fontWeight: FontWeight.w700,
                          color: label,
                        ),
                      ),
                      Text(
                        'Connected • Auto-Publish',
                        style: TextStyle(fontSize: 11, color: secondary),
                      ),
                    ],
                  ),
                ),
                Column(
                  crossAxisAlignment: CrossAxisAlignment.end,
                  children: [
                    Text(
                      '1.24M',
                      style: TextStyle(
                        fontSize: 14,
                        fontWeight: FontWeight.w700,
                        fontFeatures: HigTypography.tabularFeatures,
                        color: blue,
                      ),
                    ),
                    Text(
                      '+18.4%',
                      style: TextStyle(
                        fontSize: 10,
                        fontWeight: FontWeight.w700,
                        color: green,
                      ),
                    ),
                  ],
                ),
              ],
            ),
          ),
          const SizedBox(height: 10),
          Row(
            children: [
              Expanded(
                child: _MiniPlatformStat(
                  platform: 'YouTube',
                  value: '482K Views',
                  surface: surface,
                  label: label,
                  secondary: secondary,
                ),
              ),
              const SizedBox(width: 8),
              Expanded(
                child: _MiniPlatformStat(
                  platform: 'TikTok',
                  value: '890K Views',
                  surface: surface,
                  label: label,
                  secondary: secondary,
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }
}

class _MiniPlatformStat extends StatelessWidget {
  final String platform;
  final String value;
  final Color surface;
  final Color label;
  final Color secondary;

  const _MiniPlatformStat({
    required this.platform,
    required this.value,
    required this.surface,
    required this.label,
    required this.secondary,
  });

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 9),
      decoration: BoxDecoration(
        color: surface,
        borderRadius: BorderRadius.circular(13),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(platform, style: TextStyle(fontSize: 10, color: secondary)),
          const SizedBox(height: 2),
          Text(
            value,
            style: TextStyle(
              fontSize: 12,
              fontWeight: FontWeight.w700,
              fontFeatures: HigTypography.tabularFeatures,
              color: label,
            ),
          ),
        ],
      ),
    );
  }
}
