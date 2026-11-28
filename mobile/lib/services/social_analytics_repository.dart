import 'package:flutter/cupertino.dart';
import '../models/pipe_models.dart';

class TopAutoSubVideo {
  final String title;
  final String viewsLabel;
  final String modeBadge; // 'DUB' | 'Subs Auto'
  final String presetBadge; // 'Studio' | 'Balance' | 'Low'

  const TopAutoSubVideo({
    required this.title,
    required this.viewsLabel,
    required this.modeBadge,
    required this.presetBadge,
  });
}

class SocialAccountAnalytics {
  final String id;
  final String platform;
  final String name;
  final String handle;
  final Color brandColor;
  final String iconGlyph;
  final IconData? iconData;
  final bool connected;
  final int totalViews;
  final String monthlyGrowth;
  final String followersLabel;
  final String avgWatchTime;
  final List<double> sevenDayViewsNormalized; // 7 values in 0..100
  final List<String> sevenDayLabels;
  final List<TopAutoSubVideo> topVideos;

  const SocialAccountAnalytics({
    required this.id,
    required this.platform,
    required this.name,
    required this.handle,
    required this.brandColor,
    required this.iconGlyph,
    this.iconData,
    required this.connected,
    required this.totalViews,
    required this.monthlyGrowth,
    required this.followersLabel,
    required this.avgWatchTime,
    required this.sevenDayViewsNormalized,
    this.sevenDayLabels = const ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'],
    required this.topVideos,
  });

  SocialAccountAnalytics copyWith({bool? connected}) {
    return SocialAccountAnalytics(
      id: id,
      platform: platform,
      name: name,
      handle: handle,
      brandColor: brandColor,
      iconGlyph: iconGlyph,
      iconData: iconData,
      connected: connected ?? this.connected,
      totalViews: totalViews,
      monthlyGrowth: monthlyGrowth,
      followersLabel: followersLabel,
      avgWatchTime: avgWatchTime,
      sevenDayViewsNormalized: sevenDayViewsNormalized,
      sevenDayLabels: sevenDayLabels,
      topVideos: topVideos,
    );
  }

  static String formatViews(int views) {
    if (views >= 1000000) {
      return '${(views / 1000000).toStringAsFixed(2)}M';
    }
    if (views >= 1000) {
      return '${(views / 1000).round()}K';
    }
    return '$views';
  }

  String get formattedViews => formatViews(totalViews);
}

class SocialAnalyticsOverview {
  final List<SocialAccountAnalytics> accounts;
  final List<SocialAccountAnalytics> availableToConnect;
  final int totalAutoSubVideos;
  final String monthlyDeltaLabel;
  final bool isMockData;

  const SocialAnalyticsOverview({
    required this.accounts,
    required this.availableToConnect,
    required this.totalAutoSubVideos,
    required this.monthlyDeltaLabel,
    required this.isMockData,
  });

  int get connectedTotalViews => accounts
      .where((a) => a.connected)
      .fold(0, (sum, a) => sum + a.totalViews);

  int get connectedCount => accounts.where((a) => a.connected).length;
}

/// Clean repository interface for Creator Social Analytics.
/// Swap [MockSocialAnalyticsRepository] with a live backend implementation
/// in one line once social views endpoints are added to Pipe PC Server.
abstract class SocialAnalyticsRepository {
  Future<SocialAnalyticsOverview> fetchOverview({
    List<PublishAccount> pcPublishAccounts = const [],
    int completedJobCount = 0,
  });
}

/// Default mock implementation that merges any real connected `/api/publish/accounts`
/// from Pipe PC with realistic Facebook Page, YouTube, and TikTok view analytics.
class MockSocialAnalyticsRepository implements SocialAnalyticsRepository {
  const MockSocialAnalyticsRepository();

  @override
  Future<SocialAnalyticsOverview> fetchOverview({
    List<PublishAccount> pcPublishAccounts = const [],
    int completedJobCount = 0,
  }) async {
    // Check if the user already has a Facebook Page connected on Pipe PC
    final fbPc = pcPublishAccounts.cast<PublishAccount?>().firstWhere(
          (a) =>
              a != null &&
              a.platform.toLowerCase().contains('facebook'),
          orElse: () => null,
        );

    final accounts = <SocialAccountAnalytics>[
      SocialAccountAnalytics(
        id: fbPc?.id ?? 'acc-fb',
        platform: 'Facebook Page',
        name: fbPc?.label ?? 'Pipe Drama Reels',
        handle: fbPc != null ? 'Connected via Pipe PC' : 'fb.com/pipedramareels',
        brandColor: const Color(0xFF1877F2),
        iconGlyph: 'f',
        connected: true,
        totalViews: 1240000,
        monthlyGrowth: '+18.4%',
        followersLabel: '84.2K',
        avgWatchTime: '01:18',
        sevenDayViewsNormalized: const [45, 62, 58, 76, 84, 92, 100],
        topVideos: const [
          TopAutoSubVideo(
            title: 'Immortal Sword Master Ep 12 (EN Dub)',
            viewsLabel: '486K',
            modeBadge: 'DUB',
            presetBadge: 'Studio',
          ),
          TopAutoSubVideo(
            title: 'Sect Betrayal Climax Scene · VSR Clean',
            viewsLabel: '392K',
            modeBadge: 'Subs Auto',
            presetBadge: 'Balance',
          ),
          TopAutoSubVideo(
            title: 'Hidden Empress Returns Ep 08',
            viewsLabel: '215K',
            modeBadge: 'DUB',
            presetBadge: 'Studio',
          ),
        ],
      ),
      const SocialAccountAnalytics(
        id: 'acc-yt',
        platform: 'YouTube Channel',
        name: 'Pipe Studio Dubs',
        handle: '@PipeStudioDubs',
        brandColor: Color(0xFFFF0000),
        iconGlyph: 'YT',
        iconData: CupertinoIcons.play_fill,
        connected: true,
        totalViews: 482000,
        monthlyGrowth: '+12.1%',
        followersLabel: '31.5K',
        avgWatchTime: '02:45',
        sevenDayViewsNormalized: [38, 42, 51, 49, 68, 72, 85],
        topVideos: [
          TopAutoSubVideo(
            title: 'Full 10-Min Martial Arts Arc (AI Dub)',
            viewsLabel: '210K',
            modeBadge: 'DUB',
            presetBadge: 'Studio',
          ),
          TopAutoSubVideo(
            title: 'Cultivation Realm Breakdown · Bilingual',
            viewsLabel: '148K',
            modeBadge: 'Subs Auto',
            presetBadge: 'Balance',
          ),
        ],
      ),
      const SocialAccountAnalytics(
        id: 'acc-tt',
        platform: 'TikTok',
        name: 'Pipe Dracin Clips',
        handle: '@pipedracin',
        brandColor: Color(0xFF1C1C1E),
        iconGlyph: 'TT',
        iconData: CupertinoIcons.music_note_2,
        connected: true,
        totalViews: 890000,
        monthlyGrowth: '+24.7%',
        followersLabel: '62.9K',
        avgWatchTime: '00:42',
        sevenDayViewsNormalized: [55, 60, 74, 69, 88, 95, 91],
        topVideos: [
          TopAutoSubVideo(
            title: 'POV: Master Reveals True Power',
            viewsLabel: '512K',
            modeBadge: 'DUB',
            presetBadge: 'Balance',
          ),
          TopAutoSubVideo(
            title: 'Emotional Confrontation Cut · Clean Sub',
            viewsLabel: '264K',
            modeBadge: 'Subs Auto',
            presetBadge: 'Low',
          ),
        ],
      ),
    ];

    final available = const <SocialAccountAnalytics>[
      SocialAccountAnalytics(
        id: 'acc-ig',
        platform: 'Instagram Reels',
        name: 'pipe.drama.id',
        handle: '@pipe.drama.id',
        brandColor: Color(0xFFE1306C),
        iconGlyph: 'IG',
        iconData: CupertinoIcons.camera_fill,
        connected: false,
        totalViews: 345000,
        monthlyGrowth: '+9.5%',
        followersLabel: '24.8K',
        avgWatchTime: '00:36',
        sevenDayViewsNormalized: [40, 48, 52, 60, 58, 71, 79],
        topVideos: [
          TopAutoSubVideo(
            title: 'Cinematic Donghua Highlight Reel',
            viewsLabel: '198K',
            modeBadge: 'Subs Auto',
            presetBadge: 'Studio',
          ),
        ],
      ),
      SocialAccountAnalytics(
        id: 'acc-x',
        platform: 'X (Twitter)',
        name: 'Pipe Studio Clips',
        handle: '@pipestudioclips',
        brandColor: Color(0xFF1D1D1F),
        iconGlyph: 'X',
        connected: false,
        totalViews: 194000,
        monthlyGrowth: '+6.8%',
        followersLabel: '14.3K',
        avgWatchTime: '00:29',
        sevenDayViewsNormalized: [30, 35, 44, 41, 52, 60, 64],
        topVideos: [
          TopAutoSubVideo(
            title: 'Qwen3-TTS Expressive Acting Demo',
            viewsLabel: '128K',
            modeBadge: 'DUB',
            presetBadge: 'Studio',
          ),
        ],
      ),
    ];

    return SocialAnalyticsOverview(
      accounts: accounts,
      availableToConnect: available,
      totalAutoSubVideos: completedJobCount > 0 ? completedJobCount : 48,
      monthlyDeltaLabel: '+18.2% this month',
      isMockData: true,
    );
  }
}
