import cheer from '../assets/peeps/cheer.svg'
import device from '../assets/peeps/device.svg'
import doctor from '../assets/peeps/doctor.svg'
import learner from '../assets/peeps/learner.svg'
import teacher from '../assets/peeps/teacher.svg'
import thinker from '../assets/peeps/thinker.svg'
import wheel from '../assets/peeps/wheel.svg'

/** Open Peeps people (Pablo Stanley, CC0; assets/peeps/README.md), drawn on a coloured blob. */
export const PEEPS = { cheer, device, doctor, learner, teacher, thinker, wheel }
export type PeepName = keyof typeof PEEPS

export function Peep({ name, color = '#ddf4ff', size = 160, className = '' }: {
  name: PeepName; color?: string; size?: number; className?: string
}) {
  return (
    <div className={`peep ${className}`} style={{ width: size, height: size }} aria-hidden>
      <span className="peep-blob" style={{ background: color }} />
      <img src={PEEPS[name]} alt="" draggable={false} />
    </div>
  )
}
