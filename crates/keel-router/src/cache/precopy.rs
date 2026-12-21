//! Incrementally duplicate the large slabs, then freeze allocation metadata
//! at one scheduler cut. Encode the resulting independent image off the loop.
use super::*;
use std::time::Instant;

pub struct CacheCopy {
    parts: Vec<pages::DirectoryCopy>,
    cursor: usize,
}

pub struct FrozenCache {
    header: Vec<u8>,
    directories: Vec<pages::FrozenDirectory>,
}

impl FrozenCache {
    pub fn encode(self, origin: Instant) -> Result<Vec<u8>, String> {
        let mut out = self.header;
        for domain in self.directories {
            let offset = out.len();
            out.extend_from_slice(&[0; 8]);
            domain.export(origin, &mut out)?;
            let size = (out.len() - offset - 8) as u64;
            out[offset..offset + 8].copy_from_slice(&size.to_le_bytes());
        }
        Ok(out)
    }
}

impl ClusterCache {
    pub fn migration_precopy(&mut self) -> Result<CacheCopy, String> {
        let mut parts = Vec::new();
        for domain in &mut self.domains {
            match domain.dir.migration_precopy() {
                Ok(copy) => parts.push(copy),
                Err(e) => {
                    self.migration_stop_delta();
                    return Err(e);
                }
            }
        }
        Ok(CacheCopy { parts, cursor: 0 })
    }
}

impl CacheCopy {
    pub fn advance(&mut self, source: &ClusterCache) -> Result<bool, String> {
        if self.parts.len() != source.domains.len() {
            return Err("cache domain set changed".into());
        }
        if let Some(copy) = self.parts.get_mut(self.cursor)
            && copy.advance(&source.domains[self.cursor].dir, 4 << 20)?
        {
            self.cursor += 1;
        }
        Ok(self.cursor == self.parts.len())
    }

    pub fn freeze(self, source: &mut ClusterCache) -> Result<FrozenCache, String> {
        if self.cursor != self.parts.len() || self.parts.len() != source.domains.len() {
            return Err("incomplete cache precopy".into());
        }
        let header = source.migration_header(true)?;
        let directories = self
            .parts
            .into_iter()
            .zip(&mut source.domains)
            .map(|(copy, dom)| copy.freeze(&mut dom.dir))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(FrozenCache {
            header,
            directories,
        })
    }
}
