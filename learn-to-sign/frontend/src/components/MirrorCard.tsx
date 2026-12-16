import { Bar } from './Bar'
import { Peep } from './Peep'

/** Shown once, before the camera is used for the first time: how to see the teacher, and how to sit. */
export function MirrorCard({ mirrored, setMirrored, onDone }: {
  mirrored: boolean; setMirrored: (on: boolean) => void; onDone: () => void
}) {
  return (
    <div className="sign-screen setup">
      <div className="word-head">
        <p className="eyebrow">Before you sign</p>
        <h1 className="word">How do you want to see the teacher?</h1>
      </div>
      <div className="choices">
        <button className={`choice ${mirrored ? 'on' : ''}`} aria-pressed={mirrored} onClick={() => setMirrored(true)}>
          <b>Like a mirror</b>
          <span>Move the hand on the same side of the screen as the teacher's.</span>
        </button>
        <button className={`choice ${!mirrored ? 'on' : ''}`} aria-pressed={!mirrored} onClick={() => setMirrored(false)}>
          <b>Face to face</b>
          <span>The teacher's right hand is on your left, as when someone signs to you.</span>
        </button>
      </div>
      <div className="sit-tip">
        <Peep name="device" height={130} />
        <p><b>Sit back.</b> The camera should see you from head to waist, elbows too, like the teacher. Start and end each sign with your hands down.</p>
      </div>
      <Bar><span /><span /><button className="pill big" onClick={onDone}>Open my camera</button></Bar>
    </div>
  )
}
