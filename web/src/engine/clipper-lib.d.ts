// clipper-lib ships no types. We only use ClipperOffset.
declare module 'clipper-lib' {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const ClipperLib: any
  export default ClipperLib
}
