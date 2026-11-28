import 'package:flutter_test/flutter_test.dart';
import 'package:pipe_mobile/models/pipe_models.dart';
import 'package:pipe_mobile/models/pipe_preferences.dart';
import 'package:pipe_mobile/services/bilibili_parser.dart';
import 'package:pipe_mobile/services/pipe_api_client.dart';
import 'package:pipe_mobile/services/social_analytics_repository.dart';
import 'package:shared_preferences/shared_preferences.dart';

void main() {
  group('BilibiliShareParser', () {
    test('parses Chinese Bilibili share text with b23.tv link', () {
      const shared = '【绝世唐门 第80集】 https://b23.tv/abc1234';
      final parsed = BilibiliShareParser.parseSingle(shared);
      expect(parsed, isNotNull);
      expect(parsed!.url, 'https://b23.tv/abc1234');
      expect(parsed.title, '绝世唐门 第80集');
    });

    test('parses bili2233.cn short link', () {
      const shared = 'Check this drama https://bili2233.cn/XyZ987!';
      final parsed = BilibiliShareParser.parseSingle(shared);
      expect(parsed, isNotNull);
      expect(parsed!.url, 'https://bili2233.cn/XyZ987');
    });

    test('parses standard bilibili.com BV URL', () {
      const shared = 'https://www.bilibili.com/video/BV1xx411c7mD?p=1';
      final parsed = BilibiliShareParser.parseSingle(shared);
      expect(parsed, isNotNull);
      expect(parsed!.url, 'https://www.bilibili.com/video/BV1xx411c7mD?p=1');
    });

    test('rejects non-Bilibili URLs', () {
      final parsed =
          BilibiliShareParser.parseSingle('https://youtube.com/watch?v=123');
      expect(parsed, isNull);
    });

    test('deduplicates multi-line batch URLs', () {
      const raw = '''
【EP1】 https://b23.tv/aaa111
https://bili2233.cn/bbb222
https://b23.tv/aaa111
https://example.com/ignored
''';
      final urls = BilibiliShareParser.parseBatchUrls(raw);
      expect(urls, ['https://b23.tv/aaa111', 'https://bili2233.cn/bbb222']);
    });
  });

  group('PipePreferences v3 preset binding & migration', () {
    test('defaults to hands-free Dracin Dub bound to Balance preset', () {
      const prefs = PipePreferences();
      final cfg = prefs.buildJobConfig();
      expect(prefs.mode, SharePipelineMode.dracinMode);
      expect(prefs.qualityPreset, PipeQualityPreset.balanced);
      expect(cfg['quality_preset'], 'balanced');
      expect(cfg['require_human_review'], isFalse);
      expect(cfg['enable_dubbing'], isTrue);
      expect(cfg['dubbing_mode'], isTrue);
      expect(cfg['enable_diarization'], isTrue);
      expect(cfg['enable_character_registry'], isTrue);
      expect(cfg['enable_emotion_analysis'], isTrue);
      expect(cfg['tts_model'], 'qwen3-tts-1.7b-custom');
      expect(cfg['dubbing_audio_mode'], 'dual');
      expect(cfg['dubbing_vocal_free_bed'], isTrue);
      expect(cfg['separation_strategy'], 'dynamic_cascade');
      expect(cfg['enable_secondary_asr'], isTrue);
      expect(cfg['enable_laya_triage'], isTrue);
      expect(cfg['enable_alignment'], isFalse);
      expect(cfg['precision'], 'bfloat16');
      expect(cfg['context_window'], 4);
      expect(cfg['remove_watermark'], isTrue);
      expect(cfg['remove_hardsubs'], isTrue);
    });

    test('Studio and Low presets bind all technical backend parameters cleanly', () {
      const studioPrefs = PipePreferences(
        qualityPreset: PipeQualityPreset.studio,
      );
      final studioCfg = studioPrefs.buildJobConfig();
      expect(studioCfg['quality_preset'], 'studio');
      expect(studioCfg['enable_secondary_asr'], isTrue);
      expect(studioCfg['enable_laya_triage'], isTrue);
      expect(studioCfg['enable_alignment'], isTrue);
      expect(studioCfg['enable_audio_preprocessing'], isTrue);
      expect(studioCfg['separation_strategy'], 'dynamic_cascade');
      expect(studioCfg['dubbing_vocal_free_bed'], isTrue);
      expect(studioCfg['tts_model'], 'qwen3-tts-1.7b-custom');
      expect(studioCfg['context_window'], 6);
      expect(studioPrefs.effectiveDownloadQuality, 'best');
      expect(studioCfg['dubbing_mix'], {
        'dialogue_gain_db': 1.5,
        'bgm_gain_db': 0.0,
        'ducking_db': -6.0,
      });

      const lowPrefs = PipePreferences(
        qualityPreset: PipeQualityPreset.low,
      );
      final lowCfg = lowPrefs.buildJobConfig();
      expect(lowCfg['quality_preset'], 'low');
      expect(lowCfg['enable_secondary_asr'], isFalse);
      expect(lowCfg['enable_laya_triage'], isFalse);
      expect(lowCfg['enable_alignment'], isFalse);
      expect(lowCfg['separation_strategy'], 'tiger_only');
      expect(lowCfg['dubbing_vocal_free_bed'], isFalse);
      expect(lowCfg['tts_model'], 'qwen3-tts-0.6b');
      expect(lowCfg['precision'], 'float16');
      expect(lowCfg['context_window'], 2);
      expect(lowPrefs.effectiveDownloadQuality, '720');
    });

    test('Power-user overrides in Settings apply only when explicitly enabled', () {
      const customPrefs = PipePreferences(
        qualityPreset: PipeQualityPreset.balanced,
        useCustomPresetOverrides: true,
        ttsModel: 'cosyvoice3-0.5b',
        enableAlignment: true,
        downloadQuality: 'best',
      );
      final cfg = customPrefs.buildJobConfig();
      expect(cfg['tts_model'], 'cosyvoice3-0.5b');
      expect(cfg['enable_alignment'], isTrue);
      expect(customPrefs.effectiveDownloadQuality, 'best');
    });

    test('Subs Auto disables review and dubbing while keeping VSR and auto-publish', () {
      const prefs = PipePreferences(
        mode: SharePipelineMode.autoBypassHitl,
        autoPublishAccountIds: ['acc-1'],
        autoPublishCaptionSuffix: '#Dracin #Drama',
      );
      final cfg = prefs.buildJobConfig();
      expect(cfg['require_human_review'], isFalse);
      expect(cfg['enable_dubbing'], isFalse);
      expect(cfg['remove_watermark'], isTrue);
      expect(cfg['remove_hardsubs'], isTrue);
      expect(cfg['auto_publish_account_ids'], ['acc-1']);
      expect(cfg['auto_publish_caption'], '');
      expect(cfg['auto_publish_caption_suffix'], '#Dracin #Drama');
    });

    test('Review First keeps HITL pause enabled and dubbing disabled', () {
      const prefs = PipePreferences(mode: SharePipelineMode.standardFlow);
      final cfg = prefs.buildJobConfig();
      expect(cfg['require_human_review'], isTrue);
      expect(cfg['enable_dubbing'], isFalse);
      expect(cfg['enable_diarization'], isFalse);
    });

    test('migrates legacy v1 audio mode & TTS aliases safely', () {
      final migrated = PipePreferences.fromJson({
        'serverUrl': 'http://192.168.1.9:5173',
        'mode': 'dracin_mode',
        'ttsModel': 'qwen3-tts',
        'dubbingAudioMode': 'dubbed_only',
        'removeWatermark': false,
        'dracinBypassHitl': false,
      });
      expect(migrated.serverUrl, 'http://192.168.1.9:5173');
      expect(migrated.ttsModel, 'qwen3-tts-1.7b');
      expect(migrated.dubbingAudioMode, 'replace');
      expect(migrated.removeWatermark, isTrue);
      expect(migrated.removeHardsubs, isTrue);
      expect(migrated.dracinBypassHitl, isTrue);

      final migratedDual = PipePreferences.fromJson({
        'schemaVersion': 2,
        'ttsModel': 'cosyvoice3',
        'dubbingAudioMode': 'dual_audio',
        'removeWatermark': false,
        'removeHardsubs': false,
        'dracinBypassHitl': false,
      });
      expect(migratedDual.ttsModel, 'cosyvoice3-0.5b');
      expect(migratedDual.dubbingAudioMode, 'dual');
      expect(migratedDual.removeWatermark, isFalse);
      expect(migratedDual.removeHardsubs, isFalse);
      expect(migratedDual.dracinBypassHitl, isFalse);
    });

    test('JSON round-trip preserves v3 preset, themeMode, and onboarding fields', () {
      const original = PipePreferences(
        serverUrl: 'http://192.168.1.9:5173',
        mode: SharePipelineMode.dracinMode,
        qualityPreset: PipeQualityPreset.studio,
        useCustomPresetOverrides: true,
        themeMode: AppThemeMode.dark,
        hasSeenOnboarding: true,
        autoSubmitOnShare: false,
        targetLanguage: 'id',
        removeWatermark: true,
        removeHardsubs: false,
        ttsModel: 'qwen3-tts-0.6b',
        dubbingAudioMode: 'replace',
        dracinBypassHitl: true,
      );
      final restored = PipePreferences.fromJson(original.toJson());
      expect(restored.serverUrl, original.serverUrl);
      expect(restored.mode, SharePipelineMode.dracinMode);
      expect(restored.qualityPreset, PipeQualityPreset.studio);
      expect(restored.useCustomPresetOverrides, isTrue);
      expect(restored.themeMode, AppThemeMode.dark);
      expect(restored.hasSeenOnboarding, isTrue);
      expect(restored.autoSubmitOnShare, isFalse);
      expect(restored.targetLanguage, 'id');
      expect(restored.removeWatermark, isTrue);
      expect(restored.removeHardsubs, isFalse);
      expect(restored.ttsModel, 'qwen3-tts-0.6b');
      expect(restored.dubbingAudioMode, 'replace');
      expect(restored.dracinBypassHitl, isTrue);
    });

    test('persists has_seen_onboarding in SharedPreferences', () async {
      SharedPreferences.setMockInitialValues({});
      final initial = await PipePreferences.load();
      expect(initial.hasSeenOnboarding, isFalse);

      await PipePreferences.setHasSeenOnboarding(true);
      final sp = await SharedPreferences.getInstance();
      expect(sp.getBool(PipePreferences.onboardingSeenKey), isTrue);

      final reloaded = await PipePreferences.load();
      expect(reloaded.hasSeenOnboarding, isTrue);
    });
  });

  group('OTA Release & JobRecord helpers', () {
    test('MobileReleaseInfo detects newer build number only when APK is available', () {
      const local = LocalAppVersion(versionName: '2.0.0', versionCode: 2);
      const newer = MobileReleaseInfo(
        version: '2.0.1',
        buildNumber: 3,
        apkAvailable: true,
        apkSizeBytes: 24 * 1024 * 1024,
        downloadUrl: '/api/mobile/apk',
      );
      const same = MobileReleaseInfo(
        version: '2.0.0',
        buildNumber: 2,
        apkAvailable: true,
        apkSizeBytes: 24 * 1024 * 1024,
        downloadUrl: '/api/mobile/apk',
      );
      const missingApk = MobileReleaseInfo(
        version: '2.1.0',
        buildNumber: 4,
        apkAvailable: false,
        apkSizeBytes: 0,
        downloadUrl: '/api/mobile/apk',
      );

      expect(newer.isNewerThan(local), isTrue);
      expect(same.isNewerThan(local), isFalse);
      expect(missingApk.isNewerThan(local), isFalse);
      expect(newer.formattedSize, '24.0 MB');
    });

    test('JobRecord recognizes rendering_hardsub as active and processing', () {
      final job = JobRecord.fromJson({
        'id': 'job-1',
        'filename': 'Drama Ep 1 [BV1xx].mp4',
        'status': 'rendering_hardsub',
        'current_stage': 'hardsub_render',
        'progress': 92.5,
        'require_human_review': false,
        'hardsub_mode': 'id',
        'config': {
          'enable_dubbing': true,
          'tts_model': 'qwen3-tts-1.7b-custom',
          'remove_watermark': true,
          'remove_hardsubs': true,
          'target_language': 'en',
        },
        'metadata': {'duration_sec': 3665},
      });
      expect(job.isActive, isTrue);
      expect(job.isProcessing, isTrue);
      expect(job.hasVsrClean, isTrue);
      expect(job.targetLanguage, 'EN');
      expect(job.formattedDuration, '1h 01m');
      expect(job.stageDisplayLabel, 'VSR Clean & Render');
      expect(job.presetLabel, 'Balance');
      expect(job.sourceTypeLabel, 'File');
    });

    test('JobRecord resolves explicit quality_preset, Bilibili source, and API URLs', () {
      final job = JobRecord.fromJson({
        'id': 'abc123',
        'filename': 'Ep 12.mp4',
        'status': 'completed',
        'progress': 100,
        'require_human_review': false,
        'hardsub_mode': 'id',
        'config': {
          'quality_preset': 'studio',
          'source_url': 'https://www.bilibili.com/video/BV1xx411c7mD',
          'enable_dubbing': true,
          'target_language': 'en',
        },
      });
      expect(job.presetLabel, 'Studio');
      expect(job.sourceTypeLabel, 'Bilibili');
      expect(job.sourceSubtitle, 'bilibili.com · BV1xx411c7mD');

      final api = PipeApiClient(baseUrl: 'https://pipe.local:8443/');
      expect(api.thumbnailUrl('abc123'), 'https://pipe.local:8443/api/jobs/abc123/thumbnail');
      expect(api.mediaStreamUrl('abc123'), 'https://pipe.local:8443/api/jobs/abc123/media');
      expect(api.outputVideoUrl('abc123'), 'https://pipe.local:8443/api/jobs/abc123/output-video');
      api.dispose();
    });

    test('EpisodeSpeaker parses speaker assignment metadata cleanly', () {
      final sp = EpisodeSpeaker.fromJson({
        'speaker_id': 'SPEAKER_01',
        'character_id': 'char-7',
        'character_name': 'Lin Wan',
        'segment_count': 14,
        'total_duration_sec': 42.5,
      });
      expect(sp.speakerId, 'SPEAKER_01');
      expect(sp.characterId, 'char-7');
      expect(sp.characterName, 'Lin Wan');
      expect(sp.segmentCount, 14);
      expect(sp.totalDurationSec, 42.5);
    });

    test('MockSocialAnalyticsRepository merges PC Facebook Page and formats views', () async {
      const repo = MockSocialAnalyticsRepository();
      final ov = await repo.fetchOverview(
        pcPublishAccounts: const [
          PublishAccount(
            id: 'fb-real-1',
            platform: 'facebook',
            label: 'A Piao Drama Page',
            enabled: true,
          ),
        ],
        completedJobCount: 19,
      );
      expect(ov.isMockData, isTrue);
      expect(ov.totalAutoSubVideos, 19);
      expect(ov.accounts.first.id, 'fb-real-1');
      expect(ov.accounts.first.name, 'A Piao Drama Page');
      expect(ov.connectedCount, 3);
      expect(SocialAccountAnalytics.formatViews(ov.connectedTotalViews), '2.61M');
      expect(SocialAccountAnalytics.formatViews(482000), '482K');
    });
  });
}
