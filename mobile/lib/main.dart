import 'package:flutter/cupertino.dart';
import 'core/theme/hig_colors.dart';
import 'models/pipe_preferences.dart';
import 'screens/home_shell.dart';
import 'screens/onboarding_screen.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const PipeMobileApp());
}

class PipeMobileApp extends StatefulWidget {
  const PipeMobileApp({super.key});

  @override
  State<PipeMobileApp> createState() => _PipeMobileAppState();
}

class _PipeMobileAppState extends State<PipeMobileApp> {
  bool _ready = false;
  bool _hasSeenOnboarding = false;
  AppThemeMode _themeMode = AppThemeMode.system;

  @override
  void initState() {
    super.initState();
    _loadInitialState();
  }

  Future<void> _loadInitialState() async {
    final prefs = await PipePreferences.load();
    if (!mounted) return;
    setState(() {
      _hasSeenOnboarding = prefs.hasSeenOnboarding;
      _themeMode = prefs.themeMode;
      _ready = true;
    });
  }

  Future<void> _completeOnboarding() async {
    await PipePreferences.setHasSeenOnboarding(true);
    if (!mounted) return;
    setState(() => _hasSeenOnboarding = true);
  }

  void _handleThemeModeChanged(AppThemeMode mode) {
    if (_themeMode != mode) {
      setState(() => _themeMode = mode);
    }
  }

  void _replayOnboarding() {
    setState(() => _hasSeenOnboarding = false);
  }

  @override
  Widget build(BuildContext context) {
    return CupertinoApp(
      title: 'Pipe Studio',
      debugShowCheckedModeBanner: false,
      theme: CupertinoThemeData(
        brightness: _themeMode.brightness,
        primaryColor: HigColors.blue,
        scaffoldBackgroundColor: HigColors.groupedBackground,
        barBackgroundColor: HigColors.glassBar,
        textTheme: const CupertinoTextThemeData(
          primaryColor: HigColors.blue,
        ),
      ),
      home: !_ready
          ? const CupertinoPageScaffold(
              backgroundColor: HigColors.groupedBackground,
              child: Center(child: CupertinoActivityIndicator()),
            )
          : AnimatedSwitcher(
              duration: const Duration(milliseconds: 320),
              switchInCurve: Curves.easeOutCubic,
              switchOutCurve: Curves.easeInCubic,
              child: _hasSeenOnboarding
                  ? HomeShell(
                      key: const ValueKey('home_shell'),
                      onThemeModeChanged: _handleThemeModeChanged,
                      onReplayOnboarding: _replayOnboarding,
                    )
                  : OnboardingScreen(
                      key: const ValueKey('onboarding_screen'),
                      onComplete: _completeOnboarding,
                    ),
            ),
    );
  }
}
