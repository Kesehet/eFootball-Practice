"""Run one bounded AI match with no legacy spatial input."""
import argparse, json, os, subprocess, threading, time
from pathlib import Path
from PIL import Image

from match_recorded_ai import RecordingPhone
from phone import Phone, Play
from pitch_only import Action, CameraCoach, pitch_pixels
from tactics import match_interval


DISPATCH_INTERVAL=.10


def wait_after_gesture(kind):
    # Skill animations and exit ownership are already gated in CameraCoach.
    # Keep the separate extra pause for ball release, not a second skill wait.
    return .17 if kind in ('pass','through ball','shoot','clear') else 0.


def after_cancel(action, now, cancelled_at):
    """Never replay the interrupted touch or retain its selected direction."""
    age=now-cancelled_at
    if action is None or age<.9:
        return None
    if age>=3.0:
        return action
    if action.kind in ('space sprint','solo sprint'):
        return Action('steer',action.vector,'Fresh safe carry after a cancelled sprint')
    if action.kind in ('cover press','solo double touch','solo marseille turn','held feint'):
        return None
    return action


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--observe-only',action='store_true',help='Publish overlay without touching the game')
    parser.add_argument('--camera-profile',choices=('default','mid-range'),default='default')
    parser.add_argument('--attack-left',action='store_true')
    parser.add_argument('--own-kit',choices=('red','blue'),default='red')
    parser.add_argument('--rival-kit',choices=('red','pale','yellow','blue'),default='pale')
    parser.add_argument('--reference-gap',type=int,choices=(47,48,55),default=47)
    parser.add_argument('--confirmed-kickoff',action='store_true')
    parser.add_argument('--solo-carry-first',action='store_true')
    parser.add_argument('--possession-first',action='store_true')
    parser.add_argument('--one-held-cut',action='store_true',help='One recorded Sharp Touch test with a right-side hold, then stop')
    parser.add_argument('--held-solo-cut',action='store_true',
                        help='Use the held-right Sharp Touch on a pitch-verified solo skill line')
    parser.add_argument('--skill-evidence',action='store_true',help='Save only a few frames around skill attempts')
    parser.add_argument('--record-video',action=argparse.BooleanOptionalAction,default=True,
                        help='Save capped match footage (default: on)')
    parser.add_argument('--runtime-seconds',type=int,default=210)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    folder=args.output/time.strftime('%Y%m%d-%H%M%S')
    folder.mkdir(parents=True)
    print(folder,flush=True)
    os.environ['EFOOTBALL_CONTINUOUS_STEER']='1'
    recording=args.record_video
    if recording:
        scratch=Path(__file__).resolve().parent
        archive_setting=os.environ.get('EFOOTBALL_ARCHIVE_DIR')
        archive=Path(archive_setting) if archive_setting else None
        used=sum(p.stat().st_size for root in (scratch,archive) if root is not None and root.is_dir()
                 for p in root.rglob('*') if p.is_file())
        requested=int(os.environ.get('EFOOTBALL_AUDIT_MAX_BYTES','201326592'))
        allotted=min(requested,201326592,975_000_000-used)
        recording=allotted>=1024*1024
        if recording:
            os.environ['EFOOTBALL_AUDIT_MAX_BYTES']=str(allotted)
            os.environ.setdefault('EFOOTBALL_AUDIT_DIR',str(args.output.parent/('video-'+folder.name)))
        else:
            print('Video not saved: the project storage cap is nearly reached.',flush=True)
    phone=RecordingPhone() if recording else Phone()
    overlay=None
    if args.observe_only or os.environ.get('EFOOTBALL_LIVE_VIEW')=='1':
        from live_pitch_overlay import OverlayFeed
        overlay=OverlayFeed(Path(__file__).resolve().with_name('live-pitch.jpg'),
                            audit=folder/'Watford-Frame-by-Frame.html' if os.environ.get('EFOOTBALL_FRAME_AUDIT')=='1' else None)
        if not args.observe_only:
            send_touch=phone.send_touch
            def traced_touch(*parts):
                started=time.monotonic()
                result=send_touch(*parts)
                overlay.note_touch(parts,phone.hud_offset,started,time.monotonic())
                return result
            phone.send_touch=traced_touch
    coach=CameraCoach(not args.attack_left,kickoff=args.confirmed_kickoff,own_kit=args.own_kit,rival_kit=args.rival_kit,reference_gap=args.reference_gap,possession_first=args.possession_first,solo_carry_first=args.solo_carry_first,camera_profile=args.camera_profile)
    last,stamp,seen,step=0.,0.,None,0
    flipped=False
    touch_restarts=0
    idle_since=None
    last_idle=0.
    origin=(132.,77.5)
    skill_events=[]
    pending_skill=None
    held_cut_sent=False
    holding_press=False
    last_skill_dispatch=None
    offsets=(.12,.25,.40,.60,.85,1.15)
    def write_skill_events():
        import cv2
        remaining=3_000_000
        for i,event in enumerate(skill_events):
            for idx,(when,raw) in enumerate(event['frames']):
                crop=pitch_pixels(raw)[:855]
                scaled=cv2.cvtColor(cv2.resize(crop,(940,344),interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2BGR)
                ok, data=cv2.imencode('.jpg',scaled,[cv2.IMWRITE_JPEG_QUALITY,79])
                if not ok or data.nbytes>remaining:
                    continue
                suffix=f"{when:.3f}"
                (folder/f"skill-{i+1:02}-{idx:02}-{suffix}.jpg").write_bytes(data.tobytes())
                remaining-=data.nbytes


    def log(text):
        print(text,flush=True)
        with (folder/'play.log').open('a',encoding='utf-8') as f:
            print(f'{time.monotonic():.6f} {text}',file=f)

    try:
        phone.start()
        if not args.observe_only:
            phone.start_touch()
        stop=time.monotonic()+args.runtime_seconds
        focus=0.
        last_prediction=-10.
        cancelled_at=-100.
        while time.monotonic()<stop and not (folder/'STOP').exists():
            now=time.monotonic()
            if now>=focus:
                phone.check_game()
                focus=now+2.
            if phone.error:
                raise RuntimeError(phone.error)
            shot=phone.latest
            if not shot or shot[0]<=stamp or now-last<DISPATCH_INTERVAL:
                time.sleep(.008)
                continue
            stamp,frame=shot
            if now-stamp>.19:
                continue
            if pending_skill is not None:
                step_i=len(pending_skill['frames'])-1
                if stamp-pending_skill['at']>1.5 or step_i>=len(offsets):
                    pending_skill=None
                elif stamp-pending_skill['at']>=offsets[step_i]:
                    pending_skill['frames'].append((stamp,frame))
            if held_cut_sent:
                continue
            # Restore only the off-pitch confirmation-button columns for menu
            # detection, never the lower-center overlay for gameplay.
            menu=pitch_pixels(frame)
            menu[855:,1800:]=frame[855:,1800:]
            state=match_interval(menu)
            step=step+1 if state and seen==state else 1
            seen=state
            if state and step>=3:
                if state=='fulltime':
                    Image.fromarray(frame).save(folder/'fulltime.png')
                    log('Full time.')
                    return
                if state=='halftime-menu' and not flipped:
                    flipped=True
                    coach.flip()
                    Image.fromarray(frame).save(folder/'halftime.png')
                    log('Half time; switched attack direction.')
                    if not args.observe_only:
                        phone.command('shell','input','swipe','2020','985','2020','985','115')
                last=now
                continue
            action=coach.decide(frame,stamp)
            unheld=after_cancel(action,now,cancelled_at)
            if action is not None and unheld is None:
                coach.idle_reason='Waiting for a stable touch after Android cancelled input'
            action=unheld
            if overlay is not None:
                overlay.offer(frame,stamp,coach.overlay_view,action,coach.idle_reason,observe=args.observe_only,lanes=coach.overlay_lanes,space=coach.overlay_space)
            if args.observe_only:
                last=now
                continue
            if holding_press and (action is None or action.kind!='cover press'):
                try:
                    phone.send_touch('ping')  # ends the leased right-side hold
                except RuntimeError as error:
                    log(f'Stopped: could not confirm release of the held touch ({error}).')
                    return
                holding_press=False
            pressure=coach.press_distances
            predicted=None if coach.press_prediction is None else round(coach.press_prediction.seconds,3)
            sent=time.monotonic()
            if action is None or sent-stamp>.19 or (folder/'STOP').exists():
                if idle_since is None:
                    idle_since=sent
                if sent-idle_since>.48 and sent-last_idle>1.0:
                    reason=coach.idle_reason if action is None else "frame too old for dispatch"
                    log(json.dumps(dict(idle=reason,seconds=round(sent-idle_since,3),frame=stamp,press_distance=pressure,press_seconds=predicted)))
                    last_idle=sent
                continue
            idle_since=None
            skill_cut=action.kind in ('solo double touch','solo marseille turn')
            one_held_cut=args.one_held_cut and skill_cut
            held_variant=args.held_solo_cut and skill_cut
            dispatch_kind=('solo sharp touch' if one_held_cut or held_variant else
                           'held feint' if action.kind=='cover press' else action.kind)
            if last_skill_dispatch is not None:
                skill_sent,touch_returned,ready=last_skill_dispatch
                log(json.dumps(dict(skill_followup=action.kind,skill_sent=skill_sent,
                    touch_returned=touch_returned,ready=ready,followup_frame=stamp,followup_sent=sent)))
                last_skill_dispatch=None
            log(json.dumps(dict(kind=action.kind,gesture=dispatch_kind,vector=action.vector,reason=action.reason,frame=stamp,sent=sent,press_distance=pressure,press_seconds=predicted)))
            try:
                if action.kind=='switch_view':
                    x=2015+phone.hud_offset
                    phone.send_touch('move',x,371,x,371,0,85)
                else:
                    dx,dy=action.vector
                    phone.gesture(Play('steer' if action.kind=='cover steer' else dispatch_kind,(origin[0]+dx,origin[1]+dy),action.reason),origin)
            except RuntimeError as error:
                if touch_restarts or (folder/'STOP').exists():
                    log(f'Stopped: touch not confirmed ({error}).')
                    return
                phone.check_game()
                touch_restarts+=1
                holding_press=False
                if 'Android rejected a touch event' in str(error):
                    cancelled_at=time.monotonic()
                    log('Android cancelled the touch sequence; dropping it and yielding briefly.')
                    coach=CameraCoach(coach.right,own_kit=args.own_kit,rival_kit=args.rival_kit,
                                     reference_gap=args.reference_gap,possession_first=args.possession_first,
                                     solo_carry_first=args.solo_carry_first,camera_profile=args.camera_profile)
                    last=cancelled_at
                    continue
                log('Touch helper interrupted; resetting it once and waiting for fresh footage.')
                if phone.touch is not None and phone.touch.poll() is None:
                    phone.touch.stdin.close()
                    try:
                        phone.touch.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        phone.touch.terminate()
                        phone.touch.wait(timeout=4)
                phone.start_touch()
                coach.history.clear()
                coach.last_ball=None
                last=time.monotonic()+.30
                continue
            last=time.monotonic()
            touch_returned=last
            holding_press=action.kind=='cover press'
            coach.confirm_dispatch(action,sent)
            if one_held_cut:
                log('Single Sharp Touch dispatched; observing without steering or sprint.')
                held_cut_sent=True
                stop=min(stop,time.monotonic()+2.2)
            if (args.skill_evidence and len(skill_events)<4 and
                    action.kind in ('solo double touch','solo marseille turn')):
                pending_skill={'at':sent,'frames':[(stamp,frame)]}
                skill_events.append(pending_skill)
            last+=wait_after_gesture(action.kind)
            if skill_cut:
                last_skill_dispatch=(sent,touch_returned,last+DISPATCH_INTERVAL)
        log('Stopped at test limit or owner signal.')
    finally:
        phone.close()
        if skill_events:
            write_skill_events()


if __name__=='__main__':
    main()
