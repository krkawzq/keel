use std::marker::PhantomData;

use serde::{Deserialize, Serialize, de::DeserializeOwned};

pub type ProcName = String;
pub type EndpointName = String;

const FNV_OFFSET: u64 = 0xcbf29ce484222325;

const fn fnv(mut hash: u64, bytes: &[u8]) -> u64 {
    let mut i = 0;
    while i < bytes.len() {
        hash = (hash ^ bytes[i] as u64).wrapping_mul(0x100000001b3);
        i += 1;
    }
    hash
}

macro_rules! identifier {
    ($($name:ident),* $(,)?) => {
        $(
            #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
            #[serde(transparent)]
            pub struct $name(pub u64);
        )*
    };
}

identifier!(EpId, MethodId, Peer, SessionId, Incarnation, CallId);

impl EpId {
    pub const fn of(name: &str) -> Self {
        Self(fnv(FNV_OFFSET, name.as_bytes()))
    }
}

impl MethodId {
    pub const fn of(name: &str, version: u32) -> Self {
        Self(fnv(
            fnv(FNV_OFFSET, name.as_bytes()),
            &version.to_le_bytes(),
        ))
    }
}

impl Peer {
    pub const LOCAL: Self = Self(0);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Addr {
    pub peer: Peer,
    pub ep: EpId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StreamId {
    pub peer: Peer,
    pub id: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RequestId {
    pub peer: Peer,
    pub id: u64,
}

pub trait Value: Serialize + DeserializeOwned + Send + 'static {}
impl<T: Serialize + DeserializeOwned + Send + 'static> Value for T {}

macro_rules! descriptor {
    ($name:ident<$($arg:ident),+>) => {
        #[derive(Debug)]
        pub struct $name<$($arg),+> {
            id: MethodId,
            types: PhantomData<fn() -> ($($arg,)+)>,
        }

        impl<$($arg),+> $name<$($arg),+> {
            pub const fn new(name: &str, version: u32) -> Self {
                Self {
                    id: MethodId::of(name, version),
                    types: PhantomData,
                }
            }

            pub const fn id(&self) -> MethodId {
                self.id
            }
        }

        impl<$($arg),+> Clone for $name<$($arg),+> {
            fn clone(&self) -> Self {
                *self
            }
        }
        impl<$($arg),+> Copy for $name<$($arg),+> {}
    };
}

descriptor!(Method<Q, R>);
descriptor!(Message<T>);
descriptor!(StreamKind<H, T>);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_hash_uses_fnv1a() {
        assert_eq!(EpId::of(""), EpId(0xcbf29ce484222325));
        assert_eq!(EpId::of("hello"), EpId(0xa430d84680aabd0b));
        assert_ne!(MethodId::of("hello", 1), MethodId::of("hello", 2));
    }
}
