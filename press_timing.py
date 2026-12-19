"""Lightweight relative ball/defender tracking for the broadcast camera."""
from dataclasses import dataclass
from math import hypot, sqrt


@dataclass(frozen=True)
class PressTiming:
    defender: tuple[float, float]
    carrier_gap: float
    ball_gap: float
    seconds: float

    @property
    def phase(self):
        # Provisional real-time window; validate against visible input and exits.
        return "late" if self.seconds < .11 else "ready" if self.seconds <= .32 else "early"


def time_to_pressure(previous, current, old_ball, ball, dt):
    """Match one unambiguous defender and estimate time to the tackle radius.

    Positions are relative to the selected carrier, measured in normalized
    image pixels, not meters. The input is main-camera evidence only.
    """
    if not .14 <= dt <= .38 or old_ball is None or ball is None:
        return None

    def unique_nearest(point, options):
        ranked = sorted((hypot(point[0]-x, point[1]-y), (x, y)) for x, y in options)
        if not ranked or ranked[0][0] > 40:
            return None
        if len(ranked) > 1 and ranked[1][0]-ranked[0][0] < 12:
            return None
        return ranked[0][1]

    choices = []
    for point in current:
        x, y = point
        distance = hypot(x, y)
        if x < 12 or not 25 <= distance <= 125:
            continue
        old = unique_nearest(point, previous)
        if old is None or unique_nearest(old, current) != point:
            continue
        old_gap = hypot(old[0]-old_ball[0], old[1]-old_ball[1])
        ball_gap = hypot(x-ball[0], y-ball[1])
        speed = (old_gap-ball_gap)/dt
        if not 30 <= speed <= 220 or hypot(*old)-distance < 4:
            continue
        rx, ry = x-ball[0], y-ball[1]
        vx, vy = (rx-old[0]+old_ball[0])/dt, (ry-old[1]+old_ball[1])/dt
        # Predict intersection, not just decreasing distance to a player who passes by.
        speed2 = vx*vx+vy*vy
        dot = rx*vx+ry*vy
        c = ball_gap*ball_gap-33*33
        disc = dot*dot-speed2*c
        if dot>=0 or disc<0 or speed2==0:
            continue
        contact = 0. if c<=0 else (-dot-sqrt(disc))/speed2
        if contact>=0:
            choices.append(PressTiming(point, distance, ball_gap, contact))
    choices.sort(key=lambda p: p.seconds)
    if not choices or (len(choices)>1 and choices[1].seconds-choices[0].seconds<.11):
        return None
    return choices[0]

@dataclass(frozen=True)
class SkillPlan:
    kind: str
    defender: tuple[float, float]
    due: float
    observed_at: float


# Provisional real seconds, not measured animation thresholds.
_SKILL_LEAD = {
    'solo double touch': (.11, .20, .30),
    'solo marseille turn': (.16, .25, .35),
}


def plan_skill(now, timing, kind, previous=None):
    """Refresh a prediction without queuing input. A new sighting can't fire."""
    lead = _SKILL_LEAD.get(kind)
    if lead is None or timing is None:
        return None, False
    minimum, ideal, maximum = lead
    if not minimum<=timing.seconds<=1.5:
        return None, False
    plan = SkillPlan(kind, timing.defender, now+timing.seconds-ideal, now)
    if (previous is None or kind!=previous.kind or not .05<=now-previous.observed_at<=.28
            or hypot(previous.defender[0]-plan.defender[0], previous.defender[1]-plan.defender[1])>40):
        return plan, False
    fire = (timing.seconds<=maximum and min(plan.due,previous.due)<=now+.04
            and plan.due<=now+.07 and abs(plan.due-previous.due)<=.19)
    return plan, fire

def trial_lead(kind, observations=()):
    """Suggest the next lead from replay-labeled outcomes for this skill.

    Use real seconds before predicted contact, not uncalibrated screen meters.
    A generic turnover, unknown animation, or blocked exit is not timing evidence.
    """
    spec=_SKILL_LEAD.get(kind)
    if spec is None:
        return None
    lo,hi=.08,.62
    valid=[(lead,result) for skill,lead,result in observations
           if skill==kind and lo<=lead<=hi and result in ('too late','too early','clean exit')]
    late=[v for v,r in valid if r=='too late']
    early=[v for v,r in valid if r=='too early']
    lower=max(late,default=lo)
    upper=min(early,default=hi)
    if lower>=upper:
        return None  # Conflicting labels: review the clips, don't oscillate.
    good=[v for v,r in valid if r=='clean exit' and lower<=v<=upper]
    if good:
        return good[-1]
    if late and early:
        return round((lower+upper)/2,3)
    if late:
        return round(min(hi,lower+.06),3)
    if early:
        return round(max(lo,upper-.06),3)
    return spec[1]
