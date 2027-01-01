/** Frame styles and defaults, kept free of three.js so the bridge can read them. */

// Half sizes of the lens opening in metres, and the exponent of its outline
// (2 is an ellipse, larger is squarer). `wire` is the default rim radius.
// An `acetate` front has its nose pads built in, the others carry pads of silicone on arms.
export const EYEWEAR_STYLES = {
  none: { label: 'None' },
  round: { label: 'Round wire', rx: 0.0215, ry: 0.0208, power: 2, wire: 0.00075 },
  oval: { label: 'Oval wire', rx: 0.0218, ry: 0.0150, power: 2, wire: 0.00075 },
  rectangular: { label: 'Rectangular', rx: 0.0255, ry: 0.0158, power: 4.5, wire: 0.0013 },
  classic: { label: 'Classic acetate', rx: 0.0250, ry: 0.0195, power: 3, wire: 0.0021, drop: 0.12, acetate: true },
  aviator: { label: 'Aviator', rx: 0.0275, ry: 0.0235, power: 2.4, wire: 0.0008, drop: 0.3 },
};

export function defaultEyewearState() {
  return { style: 'none', color: '#8a6a3a', metalness: 1, size: 1, lensHeight: 1, thickness: 1, height: 0, lensColor: '#ffffff', lensOpacity: 0.06 };
}
