import android.os.SystemClock;
import android.view.InputDevice;
import android.view.InputEvent;
import android.view.MotionEvent;
import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.lang.reflect.Method;

/** Runs as an authorized ADB shell process and synthesizes display touch gestures. */
public final class PracticeTouch {
    private final Object input;
    private final Method inject;
    private static final int STEER_LEASE_MS = 225;
    private boolean steering;
    private long steerDown, steerDeadline;
    private int steerX, steerY;
    private boolean rightHeld;
    private long rightDeadline;
    private static final int FEINT_X = 1852, FEINT_Y = 750;
    private static final int FEINT_HOLD_MS = 800, FEINT_STEER_LEASE_MS = 290;

    private void releaseRight() throws Exception {
        if (!rightHeld) return;
        rightHeld = false;
        touch(steerDown, MotionEvent.ACTION_POINTER_UP | (1 << MotionEvent.ACTION_POINTER_INDEX_SHIFT),
              steerX, steerY, true, FEINT_X, FEINT_Y);
    }

    private void releaseSteer() throws Exception {
        if (!steering) return;
        try {
            releaseRight();
        } finally {
            steering = false;
            touch(steerDown, MotionEvent.ACTION_UP, steerX, steerY, false);
        }
    }

    private void expireSteer() throws Exception {
        long now = SystemClock.uptimeMillis();
        if (steering && now >= steerDeadline) releaseSteer();
        else if (rightHeld && now >= rightDeadline) releaseRight();
    }

    private void steer(int x, int y, boolean press) throws Exception {
        expireSteer();
        if (!steering) {
            steerDown = SystemClock.uptimeMillis();
            steerX = 470;
            steerY = 690;
            touch(steerDown, MotionEvent.ACTION_DOWN, steerX, steerY, false);
            steering = true;
        }
        try {
            if (press && !rightHeld) {
                touch(steerDown, MotionEvent.ACTION_POINTER_DOWN | (1 << MotionEvent.ACTION_POINTER_INDEX_SHIFT),
                      steerX, steerY, true, FEINT_X, FEINT_Y);
                rightHeld = true;
                rightDeadline = SystemClock.uptimeMillis() + FEINT_HOLD_MS;
            }
            touch(steerDown, MotionEvent.ACTION_MOVE, x, y, rightHeld, FEINT_X, FEINT_Y);
            steerX = x;
            steerY = y;
            steerDeadline = SystemClock.uptimeMillis() + (rightHeld ? FEINT_STEER_LEASE_MS : STEER_LEASE_MS);
        } catch (Exception failure) {
            releaseSteer();
            throw failure;
        }
    }

    private PracticeTouch() throws Exception {
        Class<?> type;
        try {
            type = Class.forName("android.hardware.input.InputManagerGlobal");
        } catch (ClassNotFoundException ignored) {
            type = Class.forName("android.hardware.input.InputManager");
        }
        input = type.getMethod("getInstance").invoke(null);
        inject = type.getMethod("injectInputEvent", InputEvent.class, int.class);
    }

    private void touch(long down, int action, float x, float y, boolean second) throws Exception {
        touch(down, action, x, y, second, x > 1100 ? 470 : 1760, x > 1100 ? 690 : 762);
    }

    private void touch(long down, int action, float x, float y, boolean second, float secondX, float secondY)
            throws Exception {
        int count = second ? 2 : 1;
        MotionEvent.PointerProperties[] ids = new MotionEvent.PointerProperties[count];
        MotionEvent.PointerCoords[] points = new MotionEvent.PointerCoords[count];
        for (int index = 0; index < count; index++) {
            ids[index] = new MotionEvent.PointerProperties();
            ids[index].id = index;
            ids[index].toolType = MotionEvent.TOOL_TYPE_FINGER;
            points[index] = new MotionEvent.PointerCoords();
            points[index].x = index == 0 ? x : secondX;
            points[index].y = index == 0 ? y : secondY;
            points[index].pressure = 1;
            points[index].size = 1;
        }
        MotionEvent event = MotionEvent.obtain(down, SystemClock.uptimeMillis(), action,
                count, ids, points, 0, 0, 1, 1, 0, 0, InputDevice.SOURCE_TOUCHSCREEN, 0);
        try {
            if (!Boolean.TRUE.equals(inject.invoke(input, event, 1))) {
                throw new IllegalStateException("Android rejected a touch event");
            }
        } finally {
            event.recycle();
        }
    }

    private void rightHoldLeftFlick(int x, int y, int tx, int ty, int travel, int hold) throws Exception {
        long down = SystemClock.uptimeMillis();
        int rightX = 1760, rightY = 762;
        touch(down, MotionEvent.ACTION_DOWN, rightX, rightY, false);
        try {
            SystemClock.sleep(65);
            touch(down, MotionEvent.ACTION_POINTER_DOWN | (1 << MotionEvent.ACTION_POINTER_INDEX_SHIFT),
                    rightX, rightY, true, x, y);
            try {
                for (int part = 1; part <= 6; part++) {
                    SystemClock.sleep(Math.max(1, travel / 6));
                    float fraction = part / 6f;
                    touch(down, MotionEvent.ACTION_MOVE, rightX, rightY, true,
                            x + (tx-x)*fraction, y + (ty-y)*fraction);
                }
                SystemClock.sleep(hold);
            } finally {
                touch(down, MotionEvent.ACTION_POINTER_UP | (1 << MotionEvent.ACTION_POINTER_INDEX_SHIFT),
                        rightX, rightY, true, tx, ty);
            }
        } finally {
            touch(down, MotionEvent.ACTION_UP, rightX, rightY, false);
        }
    }

    private void stroke(int x, int y, int tx, int ty, int travel, int hold, boolean second) throws Exception {
        stroke(x, y, tx, ty, travel, hold, second, (x+tx)/2f, (y+ty)/2f);
    }

    private void stroke(int x, int y, int tx, int ty, int travel, int hold, boolean second,
                        float viaX, float viaY) throws Exception {
        long down = SystemClock.uptimeMillis();
        float cx = x;
        float cy = y;
        touch(down, MotionEvent.ACTION_DOWN, cx, cy, false);
        try {
            if (second) {
                touch(down, MotionEvent.ACTION_POINTER_DOWN | (1 << MotionEvent.ACTION_POINTER_INDEX_SHIFT), cx, cy, true);
            }
            int steps = Math.max(1, (travel + 11) / 12);
            for (int step = 1; step <= steps; step++) {
                float fraction = (float)step / steps;
                long delay = down + (long)(fraction*travel) - SystemClock.uptimeMillis();
                if (delay > 0) SystemClock.sleep(delay);
                float rest = 1-fraction;
                cx = rest*rest*x + 2*rest*fraction*viaX + fraction*fraction*tx;
                cy = rest*rest*y + 2*rest*fraction*viaY + fraction*fraction*ty;
                if (travel > 0) touch(down, MotionEvent.ACTION_MOVE, cx, cy, second);
            }
            if (hold > 0) SystemClock.sleep(hold);
        } finally {
            if (second) touch(down, MotionEvent.ACTION_POINTER_UP | (1 << MotionEvent.ACTION_POINTER_INDEX_SHIFT), cx, cy, true);
            touch(down, MotionEvent.ACTION_UP, cx, cy, false);
        }
    }

    private void execute(String line) throws Exception {
        String[] args = line.split(" ");
        if (args.length == 3 && (args[0].equals("steer") || args[0].equals("steer_press"))) {
            steer(Integer.parseInt(args[1]), Integer.parseInt(args[2]), args[0].equals("steer_press"));
            return;
        }
        releaseSteer();  // Every other gesture owns its own touch sequence.
        if (line.equals("ping")) return;
        if ((args[0].equals("curve") || args[0].equals("feint_bend")) && args.length == 9) {
            if (args[0].equals("feint_bend")) {
                stroke(1760, 762, 1760, 762, 0, 27, false);
                SystemClock.sleep(40);
            }
            stroke(Integer.parseInt(args[1]), Integer.parseInt(args[2]),
                    Integer.parseInt(args[3]), Integer.parseInt(args[4]),
                    Integer.parseInt(args[5]), Integer.parseInt(args[6]), false,
                    Integer.parseInt(args[7]), Integer.parseInt(args[8]));
            return;
        }
        if ((args[0].equals("passrun") || args[0].equals("crossrun")) && args.length == 5) {
            stroke(1760, 762, Integer.parseInt(args[1]), Integer.parseInt(args[2]), 115, 0, false);
            SystemClock.sleep(34);
            int runX = Integer.parseInt(args[3]), runY = Integer.parseInt(args[4]);
            if (args[0].equals("crossrun")) {
                stroke(470, 690, runX, runY, 160, 0, false, 470-(runX-470)*1.35f, 690-(runY-690)*1.35f);
            } else {
                stroke(470, 690, runX, runY, 92, 0, false);
            }
            return;
        }
        if (args.length != 7) throw new IllegalArgumentException("Expected six gesture parameters");
        int x = Integer.parseInt(args[1]), y = Integer.parseInt(args[2]);
        int tx = Integer.parseInt(args[3]), ty = Integer.parseInt(args[4]);
        int travel = Integer.parseInt(args[5]), hold = Integer.parseInt(args[6]);
        switch (args[0]) {
            case "sharp_touch":
                rightHoldLeftFlick(x, y, tx, ty, travel, hold);
                break;
            case "double":
                stroke(x, y, x, y, 0, 32, false);
                SystemClock.sleep(58);
                stroke(x, y, x, y, 0, hold, false);
                break;
            case "feint":
                stroke(1760, 762, 1760, 762, 0, 24, false);
                SystemClock.sleep(36);
                stroke(x, y, tx, ty, travel, hold, false);
                break;
            case "placed":
                stroke(x, y, x, y, 0, 28, false);
                SystemClock.sleep(48);
                stroke(x, y, tx, ty, travel, hold, false);
                break;
            case "left_tap":
                stroke(x, y, x, y, 0, 29, false);
                SystemClock.sleep(44);
                stroke(x, y, tx, ty, travel, hold, false);
                break;
            case "rainbow":
                stroke(1760, 762, 1760, 762, 0, 27, false);
                SystemClock.sleep(37);
                stroke(x, y, x, y, 0, 27, false);
                SystemClock.sleep(53);
                stroke(x, y, x, y, 0, 31, false);
                break;
            case "stunning_shot":
            case "stunning":
            case "stunning_pull":
                stroke(470, 690, 470, 690, 0, 26, false);
                SystemClock.sleep(40);
                if (args[0].equals("stunning_shot")) {
                    stroke(x, y, x, y, 0, 27, false);
                    SystemClock.sleep(43);
                }
                if (!args[0].equals("stunning_pull")) {
                    stroke(x, y, tx, ty, travel, hold, false);
                    break;
                }
                // The stunning loft uses the same pull and release as the ordinary loft.
            case "pull":
                stroke(x, y, tx, ty, travel+55, hold, false, x-(tx-x)*1.20f, y-(ty-y)*1.20f);
                break;
            case "chip":
                stroke(x, y, x, y, 0, 27, false);
                SystemClock.sleep(45);
                stroke(x, y, tx, ty, travel+65, hold, false, (x+tx)/2f, (y+ty)/2f-160);
                break;
            case "team_press":
                stroke(x, y, tx, ty, travel+380, hold, false, x, y);
                break;
            case "shield":
                long down = SystemClock.uptimeMillis();
                touch(down, MotionEvent.ACTION_DOWN, 1760, 762, false);
                try {
                    SystemClock.sleep(170);
                    for (int tap = 0; tap < 2; tap++) {
                        touch(down, MotionEvent.ACTION_POINTER_DOWN | 256, 1760, 762, true);
                        SystemClock.sleep(33);
                        touch(down, MotionEvent.ACTION_POINTER_UP | 256, 1760, 762, true);
                        SystemClock.sleep(53);
                    }
                } finally {
                    touch(down, MotionEvent.ACTION_UP, 1760, 762, false);
                }
                break;
            case "move":
            case "dual":
                stroke(x, y, tx, ty, travel, hold, args[0].equals("dual"));
                break;
            default:
                throw new IllegalArgumentException("Unknown gesture");
        }
    }

    public static void main(String[] args) throws Exception {
        PracticeTouch touch = new PracticeTouch();
        BufferedReader reader = new BufferedReader(new InputStreamReader(System.in));
        try {
            while (true) {
                if (touch.steering) {
                    touch.expireSteer();
                    if (touch.steering && !reader.ready()) {
                        SystemClock.sleep(8);
                        continue;
                    }
                }
                String line = reader.readLine();
                if (line == null) break;
                try {
                    touch.execute(line.trim());
                    System.out.println("OK");
                } catch (Exception failure) {
                    System.out.println("ERROR " + failure.toString());
                }
                System.out.flush();
            }
        } finally {
            touch.releaseSteer();
        }
    }
}
