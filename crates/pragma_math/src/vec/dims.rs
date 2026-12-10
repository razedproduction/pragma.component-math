//! The items that depend on the dimension: constructors, tuples, axis constants, `extend` /
//! `truncate`, the common swizzles, the cross product and the convention names (DECISIONS #8).

/// Constructors, tuples and the dimension-changing conversions of a 2D vector.
macro_rules! dim2 {
    ($V:ident, $T:ty, $V3:ident, ex: ($a:literal, $b:literal, $c:literal)) => {
        impl $V {
            /// A vector from its components.
            ///
            #[doc = ex!($V, concat!("let v = V::new(", $a, ", ", $b, ");"), concat!("assert_eq!((v.x, v.y), (", $a, ", ", $b, "));"))]
            #[inline]
            #[must_use]
            pub const fn new(x: $T, y: $T) -> Self {
                Self { x, y }
            }

            /// The 3D vector `(x, y, z)`.
            ///
            #[doc = ex!($V, concat!("let v = V::new(", $a, ", ", $b, ").extend(", $c, ");"), concat!("assert_eq!(v.z, ", $c, ");"))]
            #[inline]
            #[must_use]
            pub const fn extend(self, z: $T) -> $V3 {
                $V3 { x: self.x, y: self.y, z }
            }
        }

        impl From<($T, $T)> for $V {
            #[inline]
            fn from((x, y): ($T, $T)) -> Self {
                Self { x, y }
            }
        }

        impl From<$V> for ($T, $T) {
            #[inline]
            fn from(v: $V) -> Self {
                (v.x, v.y)
            }
        }
    };
}

/// Constructors, tuples, `extend` / `truncate` and the swizzles of a 3D vector.
macro_rules! dim3 {
    ($V:ident, $T:ty, $V2:ident, $V4:ident, ex: ($a:literal, $b:literal, $c:literal, $d:literal)) => {
        impl $V {
            /// A vector from its components.
            ///
            #[doc = ex!($V, concat!("let v = V::new(", $a, ", ", $b, ", ", $c, ");"), concat!("assert_eq!((v.x, v.y, v.z), (", $a, ", ", $b, ", ", $c, "));"))]
            #[inline]
            #[must_use]
            pub const fn new(x: $T, y: $T, z: $T) -> Self {
                Self { x, y, z }
            }

            /// The 4D vector `(x, y, z, w)`.
            ///
            #[doc = ex!($V, concat!("let v = V::new(", $a, ", ", $b, ", ", $c, ").extend(", $d, ");"), concat!("assert_eq!(v.w, ", $d, ");"))]
            #[inline]
            #[must_use]
            pub const fn extend(self, w: $T) -> $V4 {
                $V4 { x: self.x, y: self.y, z: self.z, w }
            }

            /// `(x, y)`, dropping `z`.
            ///
            #[doc = ex!($V, concat!("let v = V::new(", $a, ", ", $b, ", ", $c, ");"), "assert_eq!(v.truncate(), v.xy());")]
            #[inline]
            #[must_use]
            pub const fn truncate(self) -> $V2 {
                $V2 { x: self.x, y: self.y }
            }

            /// The swizzle `(x, y)`.
            ///
            #[doc = ex!($V, concat!("let v = V::new(", $a, ", ", $b, ", ", $c, ");"), concat!("assert_eq!(v.xy().y, ", $b, ");"))]
            #[inline]
            #[must_use]
            pub const fn xy(self) -> $V2 {
                $V2 { x: self.x, y: self.y }
            }

            /// The swizzle `(x, z)`: the ground plane of a Y-up world.
            ///
            #[doc = ex!($V, concat!("let v = V::new(", $a, ", ", $b, ", ", $c, ");"), concat!("assert_eq!(v.xz().y, ", $c, ");"))]
            #[inline]
            #[must_use]
            pub const fn xz(self) -> $V2 {
                $V2 { x: self.x, y: self.z }
            }

            /// The swizzle `(y, z)`.
            ///
            #[doc = ex!($V, concat!("let v = V::new(", $a, ", ", $b, ", ", $c, ");"), concat!("assert_eq!(v.yz().x, ", $b, ");"))]
            #[inline]
            #[must_use]
            pub const fn yz(self) -> $V2 {
                $V2 { x: self.y, y: self.z }
            }
        }

        impl From<($T, $T, $T)> for $V {
            #[inline]
            fn from((x, y, z): ($T, $T, $T)) -> Self {
                Self { x, y, z }
            }
        }

        impl From<$V> for ($T, $T, $T) {
            #[inline]
            fn from(v: $V) -> Self {
                (v.x, v.y, v.z)
            }
        }
    };
}

/// Constructors, tuples, `truncate` and the swizzles of a 4D vector.
macro_rules! dim4 {
    ($V:ident, $T:ty, $V2:ident, $V3:ident, ex: ($a:literal, $b:literal, $c:literal, $d:literal)) => {
        impl $V {
            /// A vector from its components.
            ///
            #[doc = ex!($V, concat!("let v = V::new(", $a, ", ", $b, ", ", $c, ", ", $d, ");"), concat!("assert_eq!((v.x, v.y, v.z, v.w), (", $a, ", ", $b, ", ", $c, ", ", $d, "));"))]
            #[inline]
            #[must_use]
            pub const fn new(x: $T, y: $T, z: $T, w: $T) -> Self {
                Self { x, y, z, w }
            }

            /// `(x, y, z)`, dropping `w`.
            ///
            #[doc = ex!($V, concat!("let v = V::new(", $a, ", ", $b, ", ", $c, ", ", $d, ");"), "assert_eq!(v.truncate(), v.xyz());")]
            #[inline]
            #[must_use]
            pub const fn truncate(self) -> $V3 {
                $V3 { x: self.x, y: self.y, z: self.z }
            }

            /// The swizzle `(x, y)`.
            ///
            #[doc = ex!($V, concat!("let v = V::new(", $a, ", ", $b, ", ", $c, ", ", $d, ");"), concat!("assert_eq!(v.xy().y, ", $b, ");"))]
            #[inline]
            #[must_use]
            pub const fn xy(self) -> $V2 {
                $V2 { x: self.x, y: self.y }
            }

            /// The swizzle `(x, y, z)`.
            ///
            #[doc = ex!($V, concat!("let v = V::new(", $a, ", ", $b, ", ", $c, ", ", $d, ");"), concat!("assert_eq!(v.xyz().z, ", $c, ");"))]
            #[inline]
            #[must_use]
            pub const fn xyz(self) -> $V3 {
                $V3 { x: self.x, y: self.y, z: self.z }
            }
        }

        impl From<($T, $T, $T, $T)> for $V {
            #[inline]
            fn from((x, y, z, w): ($T, $T, $T, $T)) -> Self {
                Self { x, y, z, w }
            }
        }

        impl From<$V> for ($T, $T, $T, $T) {
            #[inline]
            fn from(v: $V) -> Self {
                (v.x, v.y, v.z, v.w)
            }
        }
    };
}

/// The unit axes `X`, `Y` (`Z`, `W`) of a numeric vector.
macro_rules! axes {
    ($V:ident, $z:literal, $o:literal, [$($axis:ident = ($($c:literal),+)),+]) => {
        impl $V {
            $(
                #[doc = concat!("The unit vector along +", stringify!($axis), ".")]
                ///
                #[doc = ex!($V, concat!("assert_eq!(V::", stringify!($axis), ".length_squared(), ", $o, ");"), concat!("assert_eq!(V::", stringify!($axis), ".element_sum(), ", $o, ");"))]
                pub const $axis: Self = Self::from_array([$($c),+]);
            )+
        }
    };
}

/// The negative unit axes `NEG_X`, … of a signed vector.
macro_rules! neg_axes {
    ($V:ident, [$($neg:ident = $axis:ident ($($c:expr),+)),+]) => {
        impl $V {
            $(
                #[doc = concat!("The unit vector along −", stringify!($axis), ".")]
                ///
                #[doc = ex!($V, concat!("assert_eq!(V::", stringify!($neg), ", -V::", stringify!($axis), ");"))]
                pub const $neg: Self = Self::from_array([$($c),+]);
            )+
        }
    };
}

/// The cross product and the convention names of a 3D float vector (DECISIONS #8).
macro_rules! float3 {
    ($V:ident) => {
        impl $V {
            /// The cross product, right-handed (`X.cross(Y) == Z`), each component in one fixed
            /// order: `(y·z′ − z·y′, z·x′ − x·z′, x·y′ − y·x′)`.
            ///
            #[doc = ex!($V, "assert_eq!(V::X.cross(V::Y), V::Z);", "assert_eq!(V::Y.cross(V::X), V::NEG_Z);")]
            #[inline]
            #[must_use]
            pub fn cross(self, rhs: Self) -> Self {
                Self {
                    x: self.y * rhs.z - self.z * rhs.y,
                    y: self.z * rhs.x - self.x * rhs.z,
                    z: self.x * rhs.y - self.y * rhs.x,
                }
            }

            /// Right in the engine's convention: +X.
            ///
            #[doc = ex!($V, "assert_eq!(V::RIGHT, V::X);")]
            pub const RIGHT: Self = Self::X;
            /// Up in the engine's convention: +Y.
            ///
            #[doc = ex!($V, "assert_eq!(V::UP, V::Y);")]
            pub const UP: Self = Self::Y;
            /// Forward in the engine's convention: **−Z** (a camera looks down −Z).
            ///
            #[doc = ex!($V, "assert_eq!(V::FORWARD, V::NEG_Z);", "assert_eq!(V::RIGHT.cross(V::UP), V::BACK);")]
            pub const FORWARD: Self = Self::NEG_Z;
            /// Back in the engine's convention: +Z.
            ///
            #[doc = ex!($V, "assert_eq!(V::BACK, -V::FORWARD);")]
            pub const BACK: Self = Self::Z;
        }
    };
}

/// WGSL's layout of a `vec3` (16 bytes: the 12 data bytes and 4 zero bytes; DECISIONS #25).
macro_rules! wgsl3 {
    ($V:ident, $wgsl:literal) => {
        impl $V {
            #[doc = concat!("The size of WGSL's `", $wgsl, "` in a uniform or storage buffer: 16 bytes.")]
            ///
            #[doc = ex!($V, "assert_eq!(V::WGSL_BYTE_LEN, V::BYTE_LEN + 4);")]
            pub const WGSL_BYTE_LEN: usize = 16;

            #[doc = concat!("Writes WGSL's `", $wgsl, "` layout to the first 16 bytes of `out`: the")]
            /// little-endian components as [`write_le_bytes`](Self::write_le_bytes), then 4 zero
            /// bytes of padding (DECISIONS #25). Returns `None`, writing nothing, if `out` is
            /// shorter.
            ///
            #[doc = ex!($V, "let mut buf = [0xffu8; 16];", "assert_eq!(V::ONE.write_wgsl_bytes(&mut buf), Some(()));", "assert_eq!(V::from_le_bytes(&buf), Some(V::ONE));", "assert_eq!(buf[12..], [0, 0, 0, 0]);", "assert_eq!(V::ONE.write_wgsl_bytes(&mut buf[..15]), None);")]
            #[inline]
            pub fn write_wgsl_bytes(self, out: &mut [u8]) -> Option<()> {
                let out = out.get_mut(..Self::WGSL_BYTE_LEN)?;
                self.write_le_bytes(out)?;
                for b in out.get_mut(Self::BYTE_LEN..)? {
                    *b = 0;
                }
                Some(())
            }
        }
    };
}
