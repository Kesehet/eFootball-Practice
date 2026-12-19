"""Local read-only match input monitor. Run with pythonw live_input_hud.py."""
import json
import time
import tkinter as tk
from PIL import Image,ImageOps,ImageTk
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def events(path):
    out=[]
    for line in path.read_text(encoding='utf-8',errors='replace').splitlines():
        try:
            row=json.loads(line.split(' ',1)[1])
        except (ValueError,IndexError):
            continue
        if 'sent' in row and 'kind' in row:
            out.append(row)
    return out

def main():
    app=tk.Tk()
    app.title('eFootball | Live inputs')
    app.geometry('930x680+40+70')
    app.configure(bg='#121d29')
    app.attributes('-topmost',True)
    def label(size,color):
        v=tk.Label(app,bg='#121d29',fg=color,font=('Segoe UI',size),
                   justify='left',anchor='w',wraplength=470)
        v.pack(fill='x',padx=19,pady=5)
        return v
    label(16,'#a5e6be').configure(text='LIVE INPUT MONITOR')
    viewport=tk.Frame(app,bg='#1b2936',height=285)
    viewport.pack(fill='both',expand=True,padx=14,pady=4)
    viewport.pack_propagate(False)
    picture=tk.Label(viewport,bg='#1b2936',fg='#c5d2de',text='Pitch view appears during the next bot run.')
    picture.place(relx=.5,rely=.5,anchor='center')
    state=label(10,'#b9c7d7')
    action=label(21,'white')
    detail=label(11,'#a5e6be')
    caption=label(10,'#c5d2de')
    label(9,'#aab9c9').configure(text='Frame to send is bot timing, not on-screen touch or animation latency.')
    cache=None
    rows=[]
    seen_frame=None
    def refresh():
        nonlocal cache,rows,seen_frame
        try:
            pitch=ROOT/'live-pitch.jpg'
            size=(max(1,viewport.winfo_width()-6),max(1,viewport.winfo_height()-6))
            key_frame=(pitch.stat().st_mtime_ns,size)
            if key_frame!=seen_frame and min(size)>25:
                with Image.open(pitch) as img:
                    photo=ImageTk.PhotoImage(ImageOps.contain(img,size))
                picture.configure(image=photo,text='')
                picture.image=photo
                seen_frame=key_frame
        except OSError:
            pass
        try:
            files=list(ROOT.glob('watford-*/matches/*/play.log'))
            path=max(files,key=lambda p:p.stat().st_mtime) if files else None
            key=(path,path.stat().st_mtime_ns) if path else None
            if key!=cache:
                cache=key
                rows=events(path) if path else []
            if rows:
                a=rows[-1]; age=max(0.,time.monotonic()-a['sent'])
                state.configure(text=f'LAST COMMAND SENT {age:.1f} s AGO')
                action.configure(text=str(a.get('gesture',a['kind'])).upper())
                dx,dy=a.get('vector',(0,0))
                delta=round(1000*(a['sent']-a['frame']))
                gap=f"  |  {round(1000*(a['sent']-rows[-2]['sent']))} ms since prior input" if len(rows)>1 else ''
                detail.configure(text=f'{delta} ms frame to send{gap}\nDirection: {dx:+.0f}, {dy:+.0f}')
                caption.configure(text=a.get('reason',''))
            else:
                state.configure(text='Waiting for a match log')
        except (OSError,ValueError):
            state.configure(text='Waiting for the next log update')
        app.after(180,refresh)
    refresh()
    app.mainloop()

if __name__=='__main__':
    main()
