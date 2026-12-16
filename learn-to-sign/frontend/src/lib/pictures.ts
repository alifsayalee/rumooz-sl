/**
 * Pictures: Microsoft Fluent Emoji 3D (MIT, via npm @lobehub/fluent-emoji-3d), copied to public/emoji/<code>.webp.
 * One picture per sign, as sign-language apps match signs to pictures (design plan, "What real apps do").
 * A word with no picture here shows the hand 🤟 instead.
 */
export const WORD_PICTURE: Record<string, string> = {
  hello: '1f44b', you: '1faf5', good: '1f44d', 'thank you': '1f64f', yes: '2705',
  who: '2753', what: '1f914', name: '1f4db', we: '1f46b', no: '1f645',
  friend: '1f91d', teacher: '1f9d1-200d-1f3eb', student: '1f9d1-200d-1f393', welcome: '1f917', please: '1f97a',
  mother: '1f469', papa: '1f468', brother: '1f466', sister: '1f467', wife: '1f470', husband: '1f935',
  family: '1f468-200d-1f469-200d-1f467', baby: '1f476', daughter: '1f467', son: '1f466', boy: '1f9d2', girl: '1f467',
  eat: '1f37d-fe0f', drink: '1f964', milk: '1f95b', rice: '1f35a', roti: '1fad3', bread: '1f35e', egg: '1f95a',
  sugar: '1f36c', salt: '1f9c2', tea: '1f375', apple: '1f34e', banana: '1f34c', mango: '1f96d', grape: '1f347', juice: '1f9c3',
  color: '1f3a8', red: '1f7e5', blue: '1f7e6', yellow: '1f7e8', pink: '1fa77', black: '2b1b', white: '2b1c',
  brown: '1f7eb', grey: '1fa76', purple: '1f7ea',
  happiness: '1f60a', unhappy: '1f622', angry: '1f620', worry: '1f61f', ill: '1f912',
  ache: '1f915', doctor: '1f9d1-200d-2695-fe0f', hospital: '1f3e5', medicine: '1f48a',
  school: '1f3eb', book: '1f4d5', pen: '1f58a-fe0f', pencil: '270f-fe0f', bag: '1f392',
  classroom: '1f9d1-200d-1f3eb', play: '26bd', examination: '1f4dd',
  see: '1f440', help: '1f198', find: '1f50d', use: '1f6e0-fe0f', work: '1f4bc',
  come: '1faf4', go: '1f6b6', sit: '1fa91', give: '1f381', wake: '23f0', try: '1f4aa', make: '1f528',
  new: '2728', easy: '1f44c', difficult: '1f9d7', wrong: '274c', beautiful: '1f338', hot: '1f525', cold: '1f976',
  house: '1f3e0', mosque: '1f54c', market: '1f6d2', shop: '1f3ea', road: '1f6e3-fe0f',
  garden: '1f333', city: '1f3d9-fe0f', village: '1f3e1', zoo: '1f981', cat: '1f408', dog: '1f415', cow: '1f404',
  day: '2600-fe0f', night: '1f319', evening: '1f307', today: '1f4c5', tomorrow: '1f5d3-fe0f', week: '1f5d3-fe0f',
  month: '1f4c6', year: '1f386', yesterday: '23ea', sunday: '1f4c5', friday: '1f54c',
  one: '0031-fe0f-20e3', two: '0032-fe0f-20e3', three: '0033-fe0f-20e3', four: '0034-fe0f-20e3', five: '0035-fe0f-20e3',
  six: '0036-fe0f-20e3', seven: '0037-fe0f-20e3', eight: '0038-fe0f-20e3', nine: '0039-fe0f-20e3', ten: '1f51f', '10': '1f51f',
}

/** Pictures used by the page itself. */
export const UI = {
  hand: '1f91f', party: '1f389', trophy: '1f3c6', fire: '1f525', turtle: '1f422', replay: '1f501', camera: '1f4f7',
  mirror: '1fa9e', star: '2b50', books: '1f4da', medal: '1f3c5', eyes: '1f440', muscle: '1f4aa', target: '1f3af',
  check: '2705', think: '1f914', wave: '1f44b', ruler: '1f4cf', video: '1f3a5',
}

/** Each unit's colour (banner) and picture. */
export const UNIT_LOOK: Record<string, { color: string; dark: string; picture: string }> = {
  u1: { color: '#58cc02', dark: '#46a302', picture: '1f44b' },
  u2: { color: '#ce82ff', dark: '#a568cc', picture: '1f468-200d-1f469-200d-1f467' },
  u3: { color: '#ff9600', dark: '#cc7800', picture: '1f37d-fe0f' },
  u4: { color: '#ff4b4b', dark: '#cc3c3c', picture: '1f3a8' },
  u5: { color: '#1cb0f6', dark: '#1899d6', picture: '1f60a' },
  u6: { color: '#2b70c9', dark: '#22599f', picture: '1f3eb' },
  u7: { color: '#00b8a9', dark: '#00938a', picture: '1f4aa' },
  u8: { color: '#ff86d0', dark: '#cc6ba6', picture: '2728' },
  u9: { color: '#7ac70c', dark: '#5f9b09', picture: '1f3e0' },
  u10: { color: '#ffc800', dark: '#cca000', picture: '1f319' },
  u11: { color: '#8549ba', dark: '#6a3a95', picture: '1f51f' },
}

export const pictureUrl = (code: string) => `/emoji/${code}.webp`
export const wordPicture = (word: string) => pictureUrl(WORD_PICTURE[word.toLowerCase()] ?? UI.hand)
