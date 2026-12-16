import dance from '../assets/peeps/dance.svg'
import device from '../assets/peeps/device.svg'
import doctor from '../assets/peeps/doctor.svg'
import learner from '../assets/peeps/learner.svg'
import teacher from '../assets/peeps/teacher.svg'
import wave from '../assets/peeps/wave.svg'
import wheel from '../assets/peeps/wheel.svg'

/** Open Peeps people (Pablo Stanley, CC0; assets/peeps/README.md). Side by side they are the band of people. */
export const PEEPS = { dance, device, doctor, learner, teacher, wave, wheel }
export type PeepName = keyof typeof PEEPS
export const BAND: PeepName[] = ['dance', 'device', 'doctor', 'learner', 'teacher', 'wave', 'wheel']

export function Peep({ name, height = 160, className = '' }: { name: PeepName; height?: number; className?: string }) {
  return <img src={PEEPS[name]} alt="" aria-hidden draggable={false} className={`peep ${className}`} style={{ height }} />
}

/** The band of people: the page's one picture. */
export function Band({ height = 200, className = '' }: { height?: number; className?: string }) {
  return (
    <div className={`band ${className}`} aria-hidden>
      {BAND.map(n => <img key={n} src={PEEPS[n]} alt="" draggable={false} style={{ height }} />)}
    </div>
  )
}
