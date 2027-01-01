//! Unsigned 64-bit byte arithmetic that gives an error in place of a wrap.
use super::Error;

pub fn sum(terms: &[u64]) -> Result<u64, Error> {
    terms.iter().try_fold(0u64, |total, term| total.checked_add(*term)).ok_or(Error::Overflow)
}

pub fn product(factors: &[u64]) -> Result<u64, Error> {
    factors.iter().try_fold(1u64, |total, factor| total.checked_mul(*factor)).ok_or(Error::Overflow)
}

pub fn ceil_divide(value: u64, divisor: u64) -> Result<u64, Error> {
    if divisor == 0 {
        return Err(Error::invalid("byte plan", "cannot divide a byte count by zero"));
    }
    Ok(value.div_ceil(divisor))
}

pub fn align_up(bytes: u64, alignment: u64) -> Result<u64, Error> {
    product(&[ceil_divide(bytes, alignment)?, alignment])
}
