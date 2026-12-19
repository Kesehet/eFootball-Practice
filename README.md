# eFootball Practice

Connect one Android phone over USB, allow USB debugging, and open eFootball Free Training or an Exhibition against the AI with **Touch & Flick** controls. Keep the phone in landscape and the minimap visible. Double-click **Launch eFootball Practice.cmd** to start continuous play. It assumes your team attacks the right goal. For the opposite direction, stop, choose **Left goal**, and click **Start play**. Press **Esc** or click **Stop** anytime.

In a scored match, the controller can read the team-direction indicator and correct its attack direction during open play. It also checks the keeper positions at a readable kickoff, advances the recognized halftime screen, and stops sending inputs at the recognized full-time screen. The tested HUD colors are light blue for our team and gray, white or red for the opponents.

The app reads the minimap for positioning and uses the main field view to cross-check ball control before a feint. Click **Show phone** to watch the full phone screen and decision log together, or **Show minimap** to see tracked players and targets. The bot plays through shots, replays, and supported restarts without asking you to start again. It waits when it can't distinguish the camera view or determine who takes the restart.

On defense, it positions the selected player between the ball and the likely receiver or the center of goal. It checks which lanes teammates already cover before asking the game to switch players, then checks which defender was actually selected. The yellow dashed line on the minimap shows the lane the bot is trying to close.

The app can take a goal kick, a corner, or a free kick when it recognizes our aiming view. It uses a short outlet at kickoff and can try a short throw-in when it sees our selected player next to a stationary ball outside the touchline.

The radar reader is calibrated for the practice HUD and team colors captured from the connected Samsung phone. The Windows window uses CPU decoding. The bundled Android touch helper runs over the authorized ADB connection and keeps a continuous finger-down event from the start of a through-ball slide until the end of its hold.

## Live decisions and match records

The planner targets at least 10 decisions per second during open play. It reassesses the latest decoded frame while a gesture runs. Only one touch sequence runs at once. After it finishes, the controller checks the new situation before sending another input. This lets a pass or shot play out without building up a queue of stale commands.

The log reports the planning rate over roughly three seconds of continuous play. A decision can be to wait. A gap longer than half a second resets the sample. The rate depends on the phone and the video stream. If the preview falls behind, the app shows a waiting message and tries to restart capture after five seconds without a new frame.

The desktop app saves recognized half-time and full-time screens in a dated folder under `matches`. Use the game's full-time statistics for the actual score and shot totals. The controller's counters estimate actions from the minimap.

To run from a terminal instead of the desktop app, open an AI Exhibition at kickoff and run `python match.py`. The terminal prints a folder containing `play.log`, a rolling `live.jpg` preview and the interval screens. Stop with Ctrl+C or create an empty file named `STOP` in that folder. Run only one controller at a time.

Run `python -m unittest test_match` to check the planner during held gestures, white marker detection, offside decisions and ground passes without a phone.

## Team play

In team play, the controller only shoots from a clear central lane within about 13 metres of the goal line. Otherwise it looks for a short combination, a controlled carry or a switch of play. Short escapes get up to 0.48 seconds to register. If the player still has the ball after a stalled touch, other directions remain available.

Under pressure, the controller checks where opponents are moving over the next 0.42 seconds. It favors a safe short outlet in its own half. When it needs to escape, it shortens the steering gesture to 194 ms and looks for space away from the touchline. Team-play feints are reserved for attacks beyond midfield. The controller uses field position and pressure to make these choices. It does not read individual player names or skill ratings.


The default mode compares open carries, short outlets, switches of play, pass and go, through balls, and shots on the same frame. It projects player motion from recent minimap frames and estimates who could reach the ball first at points along each passing lane. A through ball needs a moving runner who is projected to be onside at release, room ahead, and a path with time to reach and control the ball. Losing the ball near our own goal costs more in the decision than losing it near theirs. [FIFA Training Centre on building from the back](https://www.fifatrainingcentre.com/en/practice/elite-sessions/in-possession/building_from_the_back_skinner.php) · [FIFA Training Centre on balls in behind](https://www.fifatrainingcentre.com/en/game/game-insights/balls-in-behind-the-defence.php) · [Spearman et al. on pass interception and control](https://static.hudl.com/craft/downloads/SSAC17-Physics-Based-Modeling-of-Pass-Probabilities-in-Soccer.pdf)

A wide runner can start level with the carrier or a little behind. The planner aims ahead along the flank, checks the projected offside line at release and compares arrival times. Look for **Through Ball toward** in the log to identify an attempt. **Lead the winger down the line** identifies the wide route. A planner choice in an offline replay only shows what the planner would try.

The movement arrow shows heading estimated from the selected player's recent movement. A direction can be uncertain when the player is stationary. The log records an intended reception after the selected marker tracks to the intended player. The through-ball count also requires the minimap to show the loose ball ahead of the runner near the planned lane. Use **Show phone** to confirm the animation alongside the log.

### Match validation

1. Run opposed practice with **Show phone** on. Check the actual pass recipient, the ball running ahead of the through runner, and whether the dribbler retains the ball past a defender. Review any wrong recipient or intercepted lane and adjust the gesture or timing estimate using that clip.
2. Run the same Superstar AI Exhibition fixture several times. Keep teams, difficulty, control settings, and duration fixed. Record shots on target for and against, possessions lost in our own third, goals, and final scores. Free Training has no running score.
3. Compare the match results before and after a decision change. Use the clips to tell whether a failure began with tracking, the lane choice, or the touch input.

## Touch & Flick controls

With **Attacking Practice** open on the phone, double-click **Launch Attacking Practice.cmd** to open the PC app in manual mode. Click **Show phone**, choose a **Practice move**, select **Auto** or a direction, and click **Try move**. An input acknowledgment confirms the touch sequence arrived. Watch the animation and the ball to confirm the move. Feints depend on the selected **Feint Command Type**, the player's facing, and the player's available skills.

The practice menu includes ground and lofted passes, through balls, crosses, pass and go, shooting variations, dribbling changes, and advanced feints. It also lists defensive commands for a training setup with opponents.

| Action | Input | Status |
| --- | --- | --- |
| Ground pass | Flick on the right in the direction of the receiver | Used by the app |
| Through ball | Slide on the right toward the open lane, then pause before lifting | Used by the app |
| Normal shot | Double-tap the right side | Used by the app |
| Placed shot | Tap on the right, then flick toward the open side of goal | Attempted when the keeper is clearly off-center |
| Dribble or reposition | Drag and hold on the left in the direction of movement | Used by the app |
| Pressure | Hold the right side while defending | Used by the app |
| Dash dribble | Hold the right while steering on the left | Used by the app in open channels |
| Match-up | Hold the right while moving on the left to screen the ball | Used by the app near our box |
| Pass and go | Flick a pass on the right, then immediately flick a run on the left | Used by the app in the attacking half |
| Shoulder charge | Double-tap the left while defending | Manual |
| Double Touch with Advanced feints | Tap the right, then flick the left forward relative to the player's facing | Attempted by the app when there is a forward exit |
| Marseille turn with Advanced feints | Tap the right, then flick the left sideways relative to the player's facing | Attempted by the app when the defender is isolated |

[Konami Touch & Flick commands](https://www.konami.com/efootball/en/page/new_controls) · [Defensive movement and dash controls](https://www.konami.com/efootball/en/page/2022/season2_patch-notes_v1-1-4) · [Konami feint settings](https://www.konami.com/efootball/en-us/page/v5/versioninfo_v5-40) · [Advanced mobile feint gestures](https://game8.jp/efootball/576587#hl_4) · [Touch & Flick through-ball gesture](https://winning-elevenapp.com/through-pass)

## Solo dribble

Select **Solo dribble** before starting play. During open play with the ball, the planner uses the minimap to route the carrier around defenders. It checks the main view for the ball at the player's feet before attempting a shot or an advanced feint. With **Advanced** feints enabled, it can attempt Double Touch along the current heading or a Marseille Turn to the open side. Defensive decisions and mandatory restarts use the standard controls. The mode can plan from a goalkeeper's position when the game gives that keeper open-play possession.

## Football reference

Watch the first defender close the ball while a second player protects the space behind him. In Liverpool's 4–3 win over Manchester City, the press also created quick chances against a defense that hadn't reset. [Premier League extended highlights](https://www.premierleague.com/en/video/3868967/liverpool-4-3-man-city-extended-highlights-of-a-klopp-classic) · [FIFA press-and-cover coaching](https://www.fifatrainingcentre.com/en/practice/talent-coach-programme/zonal-defending/developing-defensive-coordination-in-small-groups.php)

## Setup on another PC

Install Python 3.12 or newer with Tkinter and put `python.exe` on PATH. Install Android SDK Platform-Tools and add `adb.exe` to PATH, or install it in the default Android SDK folder. Run `python -m pip install -r requirements.txt` from this folder, then open the launcher.

## Experimental visual passing (offline matches)

With an appearance gallery configured, open-play passes require visual confirmation that
the selected ball carrier faces the current radar target. The bot waits for two matching
fresh frames, and after a turn it re-ranks receivers and lanes instead of blindly sending
the originally planned pass. An ambiguous crop, missing marker or a selection jump yields
UNKNOWN. Kickoffs, other restarts, and the manual move-practice UI are unchanged.

This feature is **opt-in**. Without a configured gallery, the former radar-motion planner
is unchanged. No trained gallery ships with the repository. Use screenshots of offline
gameplay in the normal 2340×1080 capture space with the minimap visible, and keep a
consistent camera, zoom and kit pairing. Label body facing by the fixed radar axes (E is
screen-right on the radar, S is down), not by travel direction or the attacking goal.
Choose screenshots where the direction is clear and include different animations for
each of E, SE, S, SW, W, NW, N and NE. Put held-out screenshots from **different matches**
in a separate directory using the same command.

```powershell
python capture_orientation.py screenshot.png E orientation-data/gallery
python evaluate_orientation.py orientation-data/gallery orientation-data/held-out
$env:EFOOTBALL_ORIENTATION_GALLERY = (Resolve-Path orientation-data/gallery).Path
python app.py
```

For held-out UNKNOWN cases, place 97×118 marker-aligned crops directly in the held-out
`UNKNOWN` folder. The evaluator reports direction accuracy, abstention coverage and
crop-inference time. It does not report live capture latency, pass success, or Legend match
performance. The thresholds and fixed crop are unvalidated on real matches; leave the
feature off for unsupported views or until calibration results are acceptable.

To collect footage during your normal phone test, run a single offline Exhibition with
`python match.py --record-frames`. It saves up to 600 native-resolution samples at up
to 5 FPS in the match's `frames` folder. Frame filenames and `play.log` share the same
monotonic clock, so screenshots can be matched to turn and pass events. Recording is
optional, has no effect on the visual mode switch, and doesn't upload footage.

For the yellow-home / green-away radar palette (tested on Tampines Rovers vs.
Hibernian), set `$env:EFOOTBALL_RADAR_PROFILE = 'gold-mint'` before running the
offline controller. Use this preset only with that colour pairing and side assignment.
Clear the setting for the original blue/red and light kit profiles.

## Experimental pitch-camera controller

This experimental controller is for local AI matches on a personally controlled Android device connected through ADB. Start or pause the match yourself and pick the correct kit colors and attack direction for the current half. The latest pressure and outlet changes are offline-tested; a live take-on has not been verified.

```console
python match_pitch_only.py --camera-profile mid-range --own-kit red --rival-kit yellow --solo-carry-first --attack-left --no-record-video --runtime-seconds 45 --output local-runs/matches
```

Omit `--attack-left` when your current half attacks right. Use `--observe-only` to run the view without sending game input. Enable `EFOOTBALL_LIVE_VIEW=1` for the live frame and `EFOOTBALL_FRAME_AUDIT=1` for an optional sampled HTML replay. On Windows, `pythonw live_input_hud.py` opens the read-only monitor. The bundled continuous-steering helper is used by this runner; the original helper remains the default for the older runner.
