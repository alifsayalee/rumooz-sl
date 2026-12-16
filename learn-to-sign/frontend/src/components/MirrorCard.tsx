import { UI } from '../lib/pictures'
import { Bar } from './Bar'
import { Peep } from './Peep'
import { Pic } from './Pic'

/** Shown once, before the camera is used for the first time: how the mirror view works, and how to sit. */
export function MirrorCard({ mirrored, setMirrored, onDone }: {
  mirrored: boolean; setMirrored: (on: boolean) => void; onDone: () => void
}) {
  return (
    <div className="sign-screen mirror-card">
      <div className="word-head">
        <Pic code={UI.mirror} size={88} className="word-pic" />
        <div>
          <p className="kicker">Before you sign</p>
          <h1 className="word">How do you want to see the teacher?</h1>
        </div>
      </div>
      <div className="choices">
        <button className={`choice ${mirrored ? 'on' : ''}`} aria-pressed={mirrored} onClick={() => setMirrored(true)}>
          <Pic code={UI.mirror} size={64} />
          <b>Like a mirror</b>
          <span>Move the hand on the same side of the screen as the teacher's.</span>
        </button>
        <button className={`choice ${!mirrored ? 'on' : ''}`} aria-pressed={!mirrored} onClick={() => setMirrored(false)}>
          <Pic code={UI.wave} size={64} />
          <b>Face to face</b>
          <span>The teacher's right hand is on your left, as when someone signs to you.</span>
        </button>
      </div>
      <div className="sit-tip">
        <Peep name="device" color="#fff4c2" size={120} />
        <p><b>Sit back.</b> The camera should see you from head to waist, elbows too, like the teacher. Start and end each sign with your hands down.</p>
      </div>
      <Bar><span /><span /><button className="btn green big" onClick={onDone}>Open my camera</button></Bar>
    </div>
  )
}
