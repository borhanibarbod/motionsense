// A procedural illustration of activity classes, not a pose estimation model.
export function joints(activity, time) {
  const phase = time * Math.PI * 2 * 1.25 + Math.PI/4;
  const walking = activity.startsWith("WALKING");
  const stairs = activity === "WALKING_UPSTAIRS" || activity === "WALKING_DOWNSTAIRS";
  const sitting = activity === "SITTING";
  const laying = activity === "LAYING";
  const bob = walking ? Math.abs(Math.sin(phase)) * .045 : 0;
  const hip = sitting ? .99 : 1.35 + bob;
  const tilt = stairs ? .18 : walking ? .07 : 0;
  const points = {pelvis:[0,hip,0],neck:[0,hip+.68,tilt],head:[0,hip+.91,tilt+.02]};
  for (const [side, sign] of [['l',-1],['r',1]]) {
    const stride = walking ? Math.sin(phase + (sign === 1 ? Math.PI : 0)) : 0;
    const lift = walking ? Math.max(0, stride) * (stairs ? .28 : .12) : 0;
    const x=sign*.22;
    points[side+'hip']=[x*.68,hip,0];
    points[side+'knee']=[x*.8,sitting?.88:hip-.57+lift, sitting?.58:(stride*.32+.05)];
    points[side+'ankle']=[x,.13+lift,sitting?.60:stride*.53];
    points[side+'toe']=[x,.075+lift,points[side+'ankle'][2]+.19];
    points[side+'shoulder']=[sign*.34,hip+.57,tilt];
    points[side+'elbow']=[sign*.42,hip+.19,sitting?.22:-stride*.26];
    points[side+'wrist']=[sign*.44,sitting?hip+.02:hip-.13,sitting?.47:-stride*.49+.10];
  }
  if (laying) {
    for(const [key,[x,y,z]] of Object.entries(points)) points[key]=[x,.18+z*.20,y-1.3];
  }
  return points;
}
