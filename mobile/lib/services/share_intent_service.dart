import 'dart:async';
import 'package:flutter/services.dart';
import '../models/pipe_models.dart';

class ShareIntentService {
  static const MethodChannel _channel =
      MethodChannel('com.pipe.pipe_mobile/share');

  final StreamController<String> _controller =
      StreamController<String>.broadcast();
  bool _initialized = false;

  Stream<String> get onSharedText => _controller.stream;

  void init() {
    if (_initialized) return;
    _initialized = true;
    _channel.setMethodCallHandler((call) async {
      if (call.method == 'onSharedText') {
        final text = call.arguments?.toString().trim();
        if (text != null && text.isNotEmpty) {
          _controller.add(text);
        }
      }
    });
  }

  Future<String?> getInitialSharedText() async {
    try {
      final result =
          await _channel.invokeMethod<String>('getInitialSharedText');
      final trimmed = result?.trim();
      return (trimmed != null && trimmed.isNotEmpty) ? trimmed : null;
    } on MissingPluginException {
      return null;
    } catch (_) {
      return null;
    }
  }

  Future<void> showNotification({
    required int id,
    required String title,
    required String body,
  }) async {
    try {
      await _channel.invokeMethod('showNotification', {
        'id': id,
        'title': title,
        'body': body,
      });
    } catch (_) {}
  }

  Future<LocalAppVersion> getAppVersion() async {
    try {
      final res =
          await _channel.invokeMapMethod<String, dynamic>('getAppVersion');
      if (res != null) {
        return LocalAppVersion(
          versionName: (res['versionName'] ?? '2.0.0').toString(),
          versionCode: (res['versionCode'] as num?)?.toInt() ?? 2,
        );
      }
    } catch (_) {}
    return const LocalAppVersion(versionName: '2.0.0', versionCode: 2);
  }

  Future<String?> getUpdateCacheDir() async {
    try {
      return await _channel.invokeMethod<String>('getUpdateCacheDir');
    } catch (_) {
      return null;
    }
  }

  /// Launches the Android PackageInstaller for the downloaded APK.
  /// Returns `'started'` or `'needs_permission'`.
  Future<String> installApk(String apkPath) async {
    final res = await _channel.invokeMethod<String>('installApk', {
      'path': apkPath,
    });
    return res ?? 'error';
  }

  void dispose() {
    _controller.close();
  }
}
