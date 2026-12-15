/** Shown once, before the camera is used for the first time: how the mirror view works. */
export function MirrorCard({ mirrored, setMirrored, onDone }: {
  mirrored: boolean; setMirrored: (on: boolean) => void; onDone: () => void
}) {
  return (
    <div className="panel mirror-card">
      <p className="kicker">Before you sign</p>
      <h2>Your camera works like a mirror</h2>
      <p className="hint">Pick how you want to see the teacher and yourself. You can change it any time with Mirror at the top.</p>
      <div className="mirror-demo">
        <button className={mirrored ? 'on' : ''} aria-pressed={mirrored} onClick={() => setMirrored(true)}>
          <b>Mirror</b>
          Move the hand on the same side of the screen as the teacher's.
        </button>
        <button className={!mirrored ? 'on' : ''} aria-pressed={!mirrored} onClick={() => setMirrored(false)}>
          <b>Face to face</b>
          The teacher's right hand is on your left, as when someone signs to you.
        </button>
      </div>
      <p className="hint">Stand so your head, shoulders and both hands are in the picture. Start and end with your hands down.</p>
      <button className="btn primary big" onClick={onDone}>Got it, open my camera</button>
    </div>
  )
}
