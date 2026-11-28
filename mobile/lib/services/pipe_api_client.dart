import 'dart:convert';
import 'dart:io';
import 'package:http/http.dart' as http;
import '../models/pipe_models.dart';
import '../models/pipe_preferences.dart';

class PipeApiException implements Exception {
  final String message;
  final int? statusCode;

  PipeApiException(this.message, {this.statusCode});

  @override
  String toString() =>
      statusCode != null ? 'HTTP $statusCode: $message' : message;
}

class PipeApiClient {
  final String baseUrl;
  final http.Client _http;
  final Duration timeout;

  PipeApiClient({
    required String baseUrl,
    http.Client? client,
    this.timeout = const Duration(seconds: 20),
  })  : baseUrl = _normalizeBase(baseUrl),
        _http = client ?? http.Client();

  static String _normalizeBase(String url) {
    var s = url.trim();
    if (!s.startsWith('http://') && !s.startsWith('https://')) {
      s = 'https://$s';
    }
    while (s.endsWith('/')) {
      s = s.substring(0, s.length - 1);
    }
    return s;
  }

  Uri _uri(String path, [Map<String, String>? query]) {
    return Uri.parse('$baseUrl$path').replace(queryParameters: query);
  }

  dynamic _decodeResponse(http.Response res) {
    dynamic body;
    if (res.body.isNotEmpty) {
      try {
        body = jsonDecode(res.body);
      } catch (_) {
        body = res.body;
      }
    }
    if (res.statusCode < 200 || res.statusCode >= 300) {
      String detail = res.reasonPhrase ?? 'Request failed';
      if (body is Map<String, dynamic> && body['detail'] != null) {
        detail = body['detail'].toString();
      } else if (body is String && body.isNotEmpty) {
        detail = body.length > 180 ? '${body.substring(0, 180)}...' : body;
      }
      throw PipeApiException(detail, statusCode: res.statusCode);
    }
    return body;
  }

  Future<DashboardSnapshot> getDashboard() async {
    final res = await _http.get(_uri('/api/dashboard')).timeout(timeout);
    final data = _decodeResponse(res) as Map<String, dynamic>;
    return DashboardSnapshot.fromJson(data);
  }

  Future<MobileReleaseInfo> getMobileVersion() async {
    final res = await _http.get(_uri('/api/mobile/version')).timeout(timeout);
    final data = _decodeResponse(res) as Map<String, dynamic>;
    return MobileReleaseInfo.fromJson(data);
  }

  /// Streams the latest Android APK from the PC server to [savePath] with byte progress.
  Future<File> downloadMobileApk(
    String savePath, {
    String downloadPath = '/api/mobile/apk',
    void Function(int receivedBytes, int totalBytes)? onProgress,
  }) async {
    final req = http.Request('GET', _uri(downloadPath));
    final streamed = await _http.send(req).timeout(const Duration(seconds: 30));
    if (streamed.statusCode < 200 || streamed.statusCode >= 300) {
      final errBody = await streamed.stream.bytesToString();
      throw PipeApiException(
        errBody.isNotEmpty ? errBody : 'APK download failed',
        statusCode: streamed.statusCode,
      );
    }

    final total = streamed.contentLength ?? -1;
    final tmpFile = File('$savePath.part');
    final targetFile = File(savePath);
    if (!await tmpFile.parent.exists()) {
      await tmpFile.parent.create(recursive: true);
    }

    final sink = tmpFile.openWrite();
    var received = 0;
    try {
      await for (final chunk in streamed.stream) {
        sink.add(chunk);
        received += chunk.length;
        onProgress?.call(received, total);
      }
      await sink.flush();
      await sink.close();
    } catch (e) {
      await sink.close();
      if (await tmpFile.exists()) {
        await tmpFile.delete();
      }
      rethrow;
    }

    if (received <= 0) {
      if (await tmpFile.exists()) {
        await tmpFile.delete();
      }
      throw PipeApiException('Downloaded APK was empty.');
    }

    if (await targetFile.exists()) {
      await targetFile.delete();
    }
    return tmpFile.rename(savePath);
  }

  Future<void> setWorkerRunning(bool start) async {
    final path = start ? '/api/system/worker/start' : '/api/system/worker/stop';
    final res = await _http.post(_uri(path)).timeout(timeout);
    _decodeResponse(res);
  }

  Future<List<JobRecord>> listJobs({int limit = 60}) async {
    final res = await _http
        .get(_uri('/api/jobs', {'limit': '$limit'}))
        .timeout(timeout);
    final data = _decodeResponse(res) as Map<String, dynamic>;
    final raw = data['jobs'] as List? ?? const [];
    return raw
        .whereType<Map<String, dynamic>>()
        .map(JobRecord.fromJson)
        .toList();
  }

  Future<JobRecord> getJob(String jobId) async {
    final res = await _http.get(_uri('/api/jobs/$jobId')).timeout(timeout);
    final data = _decodeResponse(res) as Map<String, dynamic>;
    return JobRecord.fromJson(data['job'] as Map<String, dynamic>);
  }

  Future<List<JobLogEntry>> getJobLogs(String jobId, {int limit = 120}) async {
    final res = await _http
        .get(_uri('/api/jobs/$jobId/logs', {'limit': '$limit'}))
        .timeout(timeout);
    final data = _decodeResponse(res) as Map<String, dynamic>;
    final raw = data['logs'] as List? ?? const [];
    return raw
        .whereType<Map<String, dynamic>>()
        .map(JobLogEntry.fromJson)
        .toList();
  }

  Future<List<SubtitleSegment>> getJobSegments(String jobId) async {
    final res =
        await _http.get(_uri('/api/jobs/$jobId/segments')).timeout(timeout);
    final data = _decodeResponse(res) as Map<String, dynamic>;
    final raw = data['segments'] as List? ?? const [];
    return raw
        .whereType<Map<String, dynamic>>()
        .map(SubtitleSegment.fromJson)
        .toList();
  }

  Future<void> patchSegmentText(
    String jobId, {
    required int seqIndex,
    required String idText,
  }) async {
    final payload = {
      'segments': [
        {
          'seq_index': seqIndex,
          'id_text': idText,
          'edited': true,
        }
      ],
    };
    final res = await _http
        .patch(
          _uri('/api/jobs/$jobId/segments'),
          headers: const {'Content-Type': 'application/json'},
          body: jsonEncode(payload),
        )
        .timeout(timeout);
    _decodeResponse(res);
  }

  Future<void> approveJob(
    String jobId, {
    String? hardsubMode,
    bool? removeWatermark,
    bool? removeHardsubs,
    bool? enableDubbing,
    String? ttsModel,
    String? dubbingAudioMode,
    Map<String, double>? dubbingMix,
  }) async {
    final payload = <String, dynamic>{
      'hardsub_mode': ?hardsubMode,
      'remove_watermark': ?removeWatermark,
      'remove_hardsubs': ?removeHardsubs,
      'enable_dubbing': ?enableDubbing,
      'tts_model': ?ttsModel,
      'dubbing_audio_mode': ?dubbingAudioMode,
      'dubbing_mix': ?dubbingMix,
    };
    final res = await _http
        .post(
          _uri('/api/jobs/$jobId/approve'),
          headers: const {'Content-Type': 'application/json'},
          body: jsonEncode(payload),
        )
        .timeout(timeout);
    _decodeResponse(res);
  }

  Future<void> publishJob(
    String jobId, {
    required List<String> accountIds,
    required String caption,
  }) async {
    final payload = {
      'account_ids': accountIds,
      'caption': caption,
    };
    final res = await _http
        .post(
          _uri('/api/jobs/$jobId/publish'),
          headers: const {'Content-Type': 'application/json'},
          body: jsonEncode(payload),
        )
        .timeout(const Duration(seconds: 60));
    _decodeResponse(res);
  }

  String exportDownloadUrl(String jobId, String fmt) =>
      '$baseUrl/api/jobs/$jobId/export/$fmt';

  String thumbnailUrl(String jobId) => '$baseUrl/api/jobs/$jobId/thumbnail';

  String mediaStreamUrl(String jobId) => '$baseUrl/api/jobs/$jobId/media';

  String outputVideoUrl(String jobId) => '$baseUrl/api/jobs/$jobId/output-video';

  /// Uploads one or more local video files from device storage to
  /// `POST /api/jobs/upload` with preset-bound `config_json`.
  Future<List<JobRecord>> uploadLocalVideos({
    required List<String> filePaths,
    required PipePreferences prefs,
    SharePipelineMode? overrideMode,
    String? overrideTargetLanguage,
    PipeQualityPreset? overridePreset,
  }) async {
    if (filePaths.isEmpty) return const [];
    final req = http.MultipartRequest('POST', _uri('/api/jobs/upload'));
    req.fields['config_json'] = jsonEncode(
      prefs.buildJobConfig(
        overrideMode: overrideMode,
        overrideTargetLanguage: overrideTargetLanguage,
        overridePreset: overridePreset,
      ),
    );
    for (final path in filePaths) {
      req.files.add(await http.MultipartFile.fromPath('files', path));
    }
    final streamed = await _http.send(req).timeout(const Duration(minutes: 10));
    final res = await http.Response.fromStream(streamed);
    final data = _decodeResponse(res);
    if (data is Map<String, dynamic>) {
      final rawJobs = data['jobs'];
      if (rawJobs is List) {
        return rawJobs
            .whereType<Map<String, dynamic>>()
            .map(JobRecord.fromJson)
            .toList();
      }
      final single = data['job'];
      if (single is Map<String, dynamic>) {
        return [JobRecord.fromJson(single)];
      }
    }
    return const [];
  }

  Future<JobRecord> createJobFromUrl({
    required String url,
    String? title,
    required PipePreferences prefs,
    SharePipelineMode? overrideMode,
    String? overrideTargetLanguage,
    PipeQualityPreset? overridePreset,
  }) async {
    final effectiveQuality = overridePreset != null
        ? overridePreset.profile.downloadQuality
        : prefs.effectiveDownloadQuality;
    final payload = <String, dynamic>{
      'url': url,
      if (title != null && title.trim().isNotEmpty) 'title': title.trim(),
      'download_quality': effectiveQuality,
      'config': prefs.buildJobConfig(
        overrideMode: overrideMode,
        overrideTargetLanguage: overrideTargetLanguage,
        overridePreset: overridePreset,
      ),
    };
    final res = await _http
        .post(
          _uri('/api/jobs/from-url'),
          headers: const {'Content-Type': 'application/json'},
          body: jsonEncode(payload),
        )
        .timeout(timeout);
    final data = _decodeResponse(res) as Map<String, dynamic>;
    return JobRecord.fromJson(data['job'] as Map<String, dynamic>);
  }

  Future<({List<JobRecord> jobs, int errorCount})> createJobsBatch({
    required List<String> urls,
    required PipePreferences prefs,
    SharePipelineMode? overrideMode,
    String? overrideTargetLanguage,
    PipeQualityPreset? overridePreset,
  }) async {
    final activeMode = overrideMode ?? prefs.mode;
    final effectiveQuality = overridePreset != null
        ? overridePreset.profile.downloadQuality
        : prefs.effectiveDownloadQuality;
    final cfg = prefs.buildJobConfig(
      overrideMode: activeMode,
      overrideTargetLanguage: overrideTargetLanguage,
      overridePreset: overridePreset,
    );
    // Batch endpoint is always hands-free end-to-end
    cfg['require_human_review'] = false;

    final payload = <String, dynamic>{
      'urls': urls,
      'download_quality': effectiveQuality,
      'config': cfg,
    };
    final res = await _http
        .post(
          _uri('/api/jobs/from-urls-batch'),
          headers: const {'Content-Type': 'application/json'},
          body: jsonEncode(payload),
        )
        .timeout(timeout);
    final data = _decodeResponse(res) as Map<String, dynamic>;
    final rawJobs = data['jobs'] as List? ?? const [];
    final rawErrors = data['errors'] as List? ?? const [];
    return (
      jobs: rawJobs
          .whereType<Map<String, dynamic>>()
          .map(JobRecord.fromJson)
          .toList(),
      errorCount: rawErrors.length,
    );
  }

  Future<void> cancelJob(String jobId) async {
    final res =
        await _http.post(_uri('/api/jobs/$jobId/cancel')).timeout(timeout);
    _decodeResponse(res);
  }

  Future<void> retryJob(String jobId) async {
    final res =
        await _http.post(_uri('/api/jobs/$jobId/retry')).timeout(timeout);
    _decodeResponse(res);
  }

  Future<void> deleteJob(String jobId) async {
    final res = await _http.delete(_uri('/api/jobs/$jobId')).timeout(timeout);
    _decodeResponse(res);
  }

  Future<List<PublishAccount>> listPublishAccounts() async {
    final res =
        await _http.get(_uri('/api/publish/accounts')).timeout(timeout);
    final data = _decodeResponse(res) as Map<String, dynamic>;
    final raw = data['accounts'] as List? ?? const [];
    return raw
        .whereType<Map<String, dynamic>>()
        .map(PublishAccount.fromJson)
        .where((a) => a.enabled)
        .toList();
  }

  Future<List<CharacterRecord>> listCharacters() async {
    final res = await _http.get(_uri('/api/characters')).timeout(timeout);
    final data = _decodeResponse(res) as Map<String, dynamic>;
    final raw = data['characters'] as List? ?? const [];
    return raw
        .whereType<Map<String, dynamic>>()
        .map(CharacterRecord.fromJson)
        .toList();
  }

  Future<JobDiarizationData> getJobDiarization(String jobId) async {
    final res =
        await _http.get(_uri('/api/jobs/$jobId/diarization')).timeout(timeout);
    final data = _decodeResponse(res) as Map<String, dynamic>;
    final rawEp = data['episode_speakers'] as List? ?? const [];
    final rawChars = data['characters'] as List? ?? const [];
    final diar = data['diarization'] is Map<String, dynamic>
        ? data['diarization'] as Map<String, dynamic>
        : const <String, dynamic>{};

    final speakers = rawEp
        .whereType<Map<String, dynamic>>()
        .map(EpisodeSpeaker.fromJson)
        .toList();

    // If episode_speakers table is empty, fall back to diarization.speaker_ids
    if (speakers.isEmpty && diar['speaker_ids'] is List) {
      for (final sid in (diar['speaker_ids'] as List)) {
        final s = sid.toString().trim();
        if (s.isNotEmpty) {
          speakers.add(EpisodeSpeaker(speakerId: s));
        }
      }
    }

    return JobDiarizationData(
      episodeSpeakers: speakers,
      characters: rawChars
          .whereType<Map<String, dynamic>>()
          .map(CharacterRecord.fromJson)
          .toList(),
    );
  }

  Future<void> assignEpisodeSpeaker(
    String jobId, {
    required String speakerId,
    String? characterId,
    String? createDisplayName,
  }) async {
    final payload = <String, dynamic>{
      'speaker_id': speakerId,
      'character_id': ?characterId,
      if (createDisplayName != null && createDisplayName.trim().isNotEmpty)
        'create_display_name': createDisplayName.trim(),
      'add_reference': true,
    };
    final res = await _http
        .post(
          _uri('/api/jobs/$jobId/speakers/assign'),
          headers: const {'Content-Type': 'application/json'},
          body: jsonEncode(payload),
        )
        .timeout(timeout);
    _decodeResponse(res);
  }

  Future<void> remixDubbingAudio(
    String jobId, {
    required double dialogueGainDb,
    required double bgmGainDb,
    required double duckingDb,
  }) async {
    final payload = {
      'dialogue_gain_db': dialogueGainDb,
      'bgm_gain_db': bgmGainDb,
      'ducking_db': duckingDb,
    };
    final res = await _http
        .post(
          _uri('/api/jobs/$jobId/dubbing/remix'),
          headers: const {'Content-Type': 'application/json'},
          body: jsonEncode(payload),
        )
        .timeout(const Duration(seconds: 60));
    _decodeResponse(res);
  }

  Future<CharacterRecord> createCharacter({
    required String displayName,
    String speakingStyle = '',
    String language = 'zh',
    String notes = '',
  }) async {
    final res = await _http
        .post(
          _uri('/api/characters'),
          headers: const {'Content-Type': 'application/json'},
          body: jsonEncode({
            'display_name': displayName,
            'speaking_style': speakingStyle,
            'language': language,
            'notes': notes,
          }),
        )
        .timeout(timeout);
    final data = _decodeResponse(res) as Map<String, dynamic>;
    return CharacterRecord.fromJson(
      (data['character'] as Map<String, dynamic>?) ?? data,
    );
  }

  Future<void> updateCharacter(
    String characterId, {
    required String displayName,
    required String speakingStyle,
    required String notes,
  }) async {
    final res = await _http
        .patch(
          _uri('/api/characters/$characterId'),
          headers: const {'Content-Type': 'application/json'},
          body: jsonEncode({
            'display_name': displayName,
            'speaking_style': speakingStyle,
            'notes': notes,
          }),
        )
        .timeout(timeout);
    _decodeResponse(res);
  }

  Future<void> deleteCharacter(String characterId) async {
    final res = await _http
        .delete(_uri('/api/characters/$characterId'))
        .timeout(timeout);
    _decodeResponse(res);
  }

  void dispose() {
    _http.close();
  }
}
