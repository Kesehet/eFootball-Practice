from pathlib import Path
from match import interval_writer
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk

from academy import COMMANDS, DIRECTIONS, practice_play
from phone import Drill, Phone
from tactics import PITCH_H, PITCH_W, heading_arrow, read_radar


BG, PANEL, LINE = '#101817', '#182422', '#334744'
INK, MUTED, ACCENT = '#eef6ee', '#a4b9b0', '#b9ed7d'
BLUE, GRAY, GOLD = '#72c7fe', '#abb1c0', '#ffdc64'


class PracticeApp(tk.Tk):
    def __init__(self, autoplay=False):
        super().__init__()
        self.title('eFootball Practice')
        self.geometry('980x650')
        self.minsize(860, 580)
        self.configure(bg=BG)
        self.events = queue.Queue()
        self.phone = None
        self.autoplay = autoplay
        self.connecting = False
        self.running = False
        self.practicing = False
        self.stop_signal = threading.Event()
        self.direction = tk.StringVar(value='Right goal')
        self.play_mode = tk.StringVar(value='Team play')
        self.status = tk.StringVar(value='Connecting to the phone…')
        self.summary = tk.StringVar(value='Waiting for the practice view')
        self.decision = tk.StringVar(value='Start play to see the selected action.')
        self.radar = self.play = None
        self.phone_view = False
        self.phone_image = None
        self.last_preview = 0
        self.build()
        self.bind('<Escape>', lambda _: self.halt())
        self.protocol('WM_DELETE_WINDOW', self.exit)
        self.connect()
        self.after(100, self.poll)

    def label(self, parent, text='', variable=None, size=11, color=INK, bold=False, bg=BG):
        return tk.Label(parent, text=text, textvariable=variable, bg=bg, fg=color, anchor='w',
                        font=('Segoe UI', size, 'bold' if bold else 'normal'))

    def button(self, parent, text, command, primary=False):
        return tk.Button(parent, text=text, command=command, relief='flat', borderwidth=0,
                         padx=18, pady=8, cursor='hand2', font=('Segoe UI', 10, 'bold'),
                         bg=ACCENT if primary else LINE, fg=BG if primary else INK,
                         activebackground='#d6f8af' if primary else '#465c55',
                         activeforeground=BG if primary else INK, disabledforeground='#84998d')

    def build(self):
        header = tk.Frame(self, bg=BG)
        header.pack(fill='x', padx=30, pady=(22, 14))
        self.label(header, 'eFootball Practice', size=25, bold=True).pack(anchor='w')
        self.label(header, variable=self.status, color=MUTED).pack(anchor='w', pady=(4, 0))

        body = tk.Frame(self, bg=BG)
        body.pack(fill='both', expand=True, padx=30)
        radar_panel = tk.Frame(body, bg=PANEL, highlightbackground=LINE, highlightthickness=1)
        radar_panel.pack(side='left', fill='both', expand=True, padx=(0, 14))
        view_bar = tk.Frame(radar_panel, bg=PANEL)
        view_bar.pack(fill='x', padx=18, pady=(10, 3))
        self.view_title = tk.StringVar(value='Live minimap')
        self.label(view_bar, variable=self.view_title, bg=PANEL, size=14, bold=True).pack(side='left')
        self.view_button = self.button(view_bar, 'Show phone', self.toggle_view)
        self.view_button.pack(side='right')
        self.label(radar_panel, variable=self.summary, bg=PANEL, color=MUTED).pack(anchor='w', padx=18)
        self.canvas = tk.Canvas(radar_panel, bg=PANEL, highlightthickness=0, width=460, height=278)
        self.canvas.pack(fill='both', expand=True, padx=12, pady=(6, 0))
        self.canvas.bind('<Configure>', lambda _: self.draw())
        self.legend = tk.Frame(radar_panel, bg=PANEL)
        self.legend.pack(fill='x', padx=18, pady=(0, 15))
        for text, color in (('●  Teammate', BLUE), ('●  Opponent', GRAY), ('●  Possession', GOLD), ('◎  Target', ACCENT)):
            self.label(self.legend, text, color=color, size=9, bg=PANEL).pack(side='left', padx=(0, 12))
        self.label(radar_panel, variable=self.decision, color=ACCENT, size=10, bg=PANEL).pack(
            fill='x', padx=18, pady=(0, 14))

        log_panel = tk.Frame(body, bg=PANEL, width=312, highlightbackground=LINE, highlightthickness=1)
        log_panel.pack(side='right', fill='y')
        log_panel.pack_propagate(False)
        self.label(log_panel, 'Decision log', bg=PANEL, size=14, bold=True).pack(anchor='w', padx=16, pady=(14, 9))
        self.log_view = tk.Text(log_panel, state='disabled', wrap='word', bg=PANEL, fg=INK,
                               font=('Segoe UI', 10), relief='flat', highlightthickness=0,
                               selectbackground=LINE, padx=3, spacing3=9)
        self.log_view.pack(fill='both', expand=True, padx=13, pady=(0, 10))
        self.log('Open Free Training with Touch & Flick controls. Play continues across restarts and shots.')

        bar = tk.Frame(self, bg=BG)
        bar.pack(fill='x', padx=30, pady=17)
        self.label(bar, 'Attack toward', color=MUTED).pack(side='left', padx=(0, 9))
        self.direction_box = ttk.Combobox(bar, state='readonly', textvariable=self.direction,
                                          values=('Right goal', 'Left goal'), width=12)
        self.direction_box.pack(side='left')
        self.mode_box = ttk.Combobox(bar, state='readonly', textvariable=self.play_mode,
                                     values=('Team play', 'Solo dribble'), width=14)
        self.mode_box.pack(side='left', padx=(12, 0))
        self.reconnect = self.button(bar, 'Reconnect', self.connect)
        self.reconnect.pack(side='left', padx=13)
        self.start_button = self.button(bar, 'Start play', self.start_drill, primary=True)
        self.start_button.pack(side='right')
        self.stop_button = self.button(bar, 'Stop  ·  Esc', self.halt)
        self.stop_button.pack(side='right', padx=10)
        practice = tk.Frame(self, bg=BG)
        practice.pack(fill='x', padx=30, pady=(0, 15))
        self.label(practice, 'Practice move', color=MUTED).pack(side='left', padx=(0, 9))
        self.move_box = ttk.Combobox(practice, state='readonly', values=COMMANDS, width=25)
        self.move_box.set('Through ball')
        self.move_box.pack(side='left')
        self.aim_box = ttk.Combobox(practice, state='readonly', values=('Auto', *DIRECTIONS), width=10)
        self.aim_box.set('Auto')
        self.aim_box.pack(side='left', padx=9)
        self.try_button = self.button(practice, 'Try move', self.try_move)
        self.try_button.pack(side='left')
        self.sync_buttons()

    def try_move(self):
        if self.running or self.practicing or not self.phone:
            return
        self.practicing = True
        self.sync_buttons()
        args = (self.move_box.get(), self.aim_box.get(), self.direction.get() == 'Right goal')
        threading.Thread(target=self.run_move, args=args, daemon=True).start()

    def run_move(self, command, aim, attack_right):
        try:
            self.phone.check_game()
            self.phone.start_touch()
            snapshot = self.phone.latest
            if not snapshot or time.monotonic()-snapshot[0] > 1:
                raise RuntimeError('The phone preview is out of date.')
            radar, play, origin = practice_play(snapshot[1], command, aim, attack_right)
            self.events.put(('radar', (radar, play)))
            self.phone.practice_gesture(play, origin, attack_right)
            result = f'{command} input sent. Check the phone view for the result.'
        except Exception as exc:
            result = f'Move interrupted. {exc}'
        self.events.put(('practice done', result))

    def log(self, message):
        self.log_view.configure(state='normal')
        self.log_view.insert('end', f'{time.strftime("%H:%M:%S")}  {message}\n')
        if int(self.log_view.index('end-1c').split('.')[0]) > 500:
            self.log_view.delete('1.0', '51.0')
        self.log_view.see('end')
        self.log_view.configure(state='disabled')

    def sync_buttons(self):
        snapshot = self.phone.latest if self.phone else None
        live = snapshot is not None and time.monotonic()-snapshot[0] < 1 and not self.phone.error
        idle = not self.running and not self.practicing
        self.try_button.configure(state='normal' if live and idle else 'disabled')
        self.start_button.configure(state='normal' if live and idle else 'disabled')
        self.reconnect.configure(state='disabled' if self.connecting or not idle else 'normal')
        self.stop_button.configure(state='normal' if self.running else 'disabled')
        self.direction_box.configure(state='disabled' if self.running else 'readonly')
        self.mode_box.configure(state='disabled' if not idle else 'readonly')

    def connect(self):
        if self.connecting or self.running or self.practicing:
            return
        if self.phone is not None:
            self.phone.close()
        self.phone = self.radar = self.play = None
        self.connecting = True
        self.status.set('Connecting to the phone…')
        self.summary.set('Waiting for the practice view')
        self.sync_buttons()
        threading.Thread(target=self.connect_phone, daemon=True).start()

    def connect_phone(self):
        phone = None
        try:
            phone = Phone()
            phone.start()
            deadline = time.monotonic()+20
            while phone.latest is None:
                if phone.error or time.monotonic() > deadline:
                    raise RuntimeError(phone.error or 'No video received. Unlock the phone and retry.')
                if self.stop_signal.wait(.10):
                    phone.close()
                    return
            if self.stop_signal.is_set():
                phone.close()
                return
            self.events.put(('connected', phone))
        except Exception as exc:
            if phone is not None:
                phone.close()
            self.events.put(('connection error', str(exc)))

    def start_drill(self):
        self.running = True
        self.stop_signal.clear()
        self.autoplay = False
        self.status.set('Continuous play running')
        self.log('Continuous play started.')
        self.sync_buttons()
        threading.Thread(target=self.run_drill, args=(self.direction.get() == 'Right goal',
                         self.play_mode.get() == 'Solo dribble'), daemon=True).start()

    def run_drill(self, attack_right, solo=False):
        try:
            self.phone.check_game()
            folder = Path(__file__).parent / 'matches' / time.strftime('%Y%m%d-%H%M%S')
            drill = Drill(self.phone, attack_right, lambda text: self.events.put(('log', text)),
                          self.stop_signal, lambda radar, play: self.events.put(('radar', (radar, play))),
                          on_side=lambda direction: self.events.put(('attack direction', direction)), solo=solo,
                          on_interval=interval_writer(folder))
            result = drill.run()
            if (folder / 'fulltime.png').exists():
                self.events.put(('log', f'Match screens saved in {folder}'))
        except Exception as exc:
            result = f'Play stopped: {exc}'
        self.events.put(('finished', result))

    def halt(self):
        if self.running:
            self.stop_signal.set()
            self.status.set('Stopping…')

    def toggle_view(self):
        self.phone_view = not self.phone_view
        self.view_title.set('Live phone view' if self.phone_view else 'Live minimap')
        self.view_button.configure(text='Show minimap' if self.phone_view else 'Show phone')
        self.draw()

    def exit(self):
        self.stop_signal.set()
        if self.phone is not None:
            self.phone.close()
        while not self.events.empty():
            kind, value = self.events.get_nowait()
            if kind == 'connected':
                value.close()
        self.destroy()

    def poll(self):
        redraw = False
        while not self.events.empty():
            kind, value = self.events.get_nowait()
            if kind == 'connected':
                self.phone = value
                self.connecting = False
                self.status.set('Phone connected · preview')
                if self.autoplay:
                    self.start_drill()
            elif kind == 'connection error':
                self.connecting = False
                self.status.set('Phone unavailable')
                self.log(value)
            elif kind == 'log':
                self.log(value)
            elif kind == 'practice done':
                self.practicing = False
                self.log(value)
            elif kind == 'attack direction':
                self.direction.set(value)
            elif kind == 'radar':
                self.radar, self.play = value
                redraw = True
            elif kind == 'finished':
                self.running = False
                self.stop_signal.clear()
                self.status.set('Phone connected · preview')
                self.log(value)
                self.play = None
                redraw = True
        snapshot = self.phone.latest if self.phone else None
        if self.phone is not None and not self.running:
            if self.phone.error:
                self.log(self.phone.error)
                self.phone.close()
                self.phone = self.radar = None
                self.status.set('Phone stream disconnected')
                redraw = True
            elif snapshot and snapshot[0] - self.last_preview > .18:
                self.last_preview, frame = snapshot
                self.radar = read_radar(frame)
                redraw = True
        if self.phone and (not snapshot or time.monotonic()-snapshot[0] >= 1):
            self.canvas.delete('all')
            self.canvas.create_text(self.canvas.winfo_width()/2, self.canvas.winfo_height()/2,
                                    text='Waiting for live video', fill=INK)
        elif redraw or (snapshot and self.phone_view):
            self.draw()
        self.sync_buttons()
        self.after(100, self.poll)

    def draw(self):
        c = self.canvas
        c.delete('all')
        radar = self.radar
        self.show_decision(radar)
        if self.phone_view:
            snapshot = self.phone.latest if self.phone else None
            if snapshot:
                _, frame = snapshot
                img = Image.fromarray(frame)
                img.thumbnail((max(1, c.winfo_width()-12), max(1, c.winfo_height()-24)), Image.Resampling.BILINEAR)
                self.phone_image = ImageTk.PhotoImage(img)
                c.create_image(c.winfo_width()/2, c.winfo_height()/2, image=self.phone_image)
            return
        scale = max(.01, min((c.winfo_width()-30)/PITCH_W, (c.winfo_height()-24)/PITCH_H))
        x0 = (c.winfo_width()-scale*PITCH_W)/2
        y0 = (c.winfo_height()-scale*PITCH_H)/2

        def rect(x1, y1, x2, y2, **options):
            c.create_rectangle(x0+x1*scale, y0+y1*scale, x0+x2*scale, y0+y2*scale, **options)

        def circle(x, y, radius, **options):
            c.create_oval(x0+(x-radius)*scale, y0+(y-radius)*scale,
                          x0+(x+radius)*scale, y0+(y+radius)*scale, **options)

        for index in range(8):
            rect(index*33, 0, (index+1)*33, PITCH_H, fill=('#294a3b' if index % 2 else '#254436'), outline='')
        markings = '#638777'
        rect(0, 0, PITCH_W, PITCH_H, outline=markings)
        c.create_line(x0+132*scale, y0, x0+132*scale, y0+155*scale, fill=markings)
        circle(132, 77.5, 23, outline=markings)
        for direction in (1, -1):
            edge = 0 if direction == 1 else PITCH_W
            for width, half in ((42, 49), (13, 23)):
                rect(edge, 77.5-half, edge+width*direction, 77.5+half, outline=markings)

        if radar is None or not radar.controls_visible:
            return
        for points, color in ((radar.teammates, BLUE), (radar.opponents, GRAY)):
            for x, y in points:
                circle(x, y, 3.3, fill=color, outline=BG)
        if radar.selected:
            circle(*radar.selected, 4.8, fill=BLUE, outline=INK)
        if radar.ball:
            circle(*radar.ball, 4.1 if radar.carrier else 2.8, fill=GOLD, outline=BG)
        if self.play and (origin := radar.carrier or radar.selected):
            x, y = origin
            tx, ty = self.play.target
            if self.play.lane:
                (bx, by), (lx, ly) = self.play.lane
                c.create_line(x0+bx*scale, y0+by*scale, x0+lx*scale, y0+ly*scale,
                              fill=GOLD, dash=(3, 4), width=2)
            c.create_line(x0+x*scale, y0+y*scale, x0+tx*scale, y0+ty*scale,
                          fill=ACCENT, dash=(4, 3), arrow='last')
            circle(tx, ty, 6, outline=ACCENT, width=2)
            if self.play.receiver:
                circle(*self.play.receiver, 5.4, outline=INK, width=1)
            if self.play.run_to:
                rx, ry = self.play.run_to
                c.create_line(x0+x*scale, y0+y*scale, x0+rx*scale, y0+ry*scale,
                              fill=BLUE, dash=(2, 3), arrow='last')

    def show_decision(self, radar):
        if radar is None or not radar.controls_visible:
            restart = radar is not None and radar.phase == 'restart'
            self.summary.set('Set piece detected' if restart else 'Waiting for the practice view')
            self.decision.set('Reading the restart and waiting for open play.' if restart else 'Waiting for a readable minimap.')
            return
        ball_text = {'own': 'Our possession', 'opponent': 'Opponent possession', 'loose': 'Loose ball'}.get(
            radar.phase, 'Possession unclear')
        count = len(radar.teammates) + (radar.selected is not None)
        direction = f'   ·   Movement {heading_arrow(radar.heading)}' if radar.heading else ''
        self.summary.set(f'{ball_text}   ·   {count} teammates   ·   {len(radar.opponents)} opponents{direction}')
        if self.play:
            self.decision.set(f'{self.play.kind.title()}  ·  {self.play.reason}')
        elif self.running:
            self.decision.set('Reading the ball and checking available options…')
        else:
            self.decision.set('Start play to see the selected action.')


if __name__ == '__main__':
    PracticeApp(autoplay='--autoplay' in sys.argv[1:]).mainloop()
