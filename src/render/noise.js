/**
 * Smooth noise for the shaders of skin, eyes, teeth and tongue.
 *
 * The corner two cells share must get the same number from both. Reckoned with decimals it did not on phones, whose chips
 * round otherwise, and rows of light and dark dots ran over the skin. Whole numbers come out the same everywhere.
 */
export const NOISE = /* glsl */ `
        float lattice(ivec2 i) {
          uvec2 q = uvec2(i) * uvec2(1597334673U, 3812015801U);
          return float(((q.x ^ q.y) * 1597334673U) >> 8) / 16777215.0;
        }

        float valueNoise(vec2 p) {
          vec2 c = floor(p);
          ivec2 i = ivec2(c);
          vec2 f = p - c;
          vec2 u = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(lattice(i), lattice(i + ivec2(1, 0)), u.x),
            mix(lattice(i + ivec2(0, 1)), lattice(i + ivec2(1, 1)), u.x),
            u.y
          );
        }
`;
