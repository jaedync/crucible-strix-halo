//! The reference of the decoder tests: ImagingGifDecode with one input byte and one pixel at a time.
use super::{CODEC_BROKEN, CODEC_CONFIG, CODEC_OVERRUN, GIFBITS, GIFTABLE};
use crate::vision::pil::{Decoder, Im};

const GIFBUFFER: usize = GIFTABLE;

pub struct GifDecoder {
    state: i32,
    bits: i32,
    interlace: i32,
    step: usize,
    repeat: usize,
    xsize: usize,
    ysize: usize,
    xoff: usize,
    yoff: usize,
    x: usize,
    y: usize,
    clear: usize,
    end: usize,
    next: usize,
    codesize: usize,
    codemask: usize,
    bitbuffer: u32,
    bitcount: usize,
    blocksize: usize,
    buffer: Vec<u8>,
    bufferindex: usize,
    lastdata: u8,
    lastcode: usize,
    data: Vec<u8>,
    link: Vec<usize>,
}

impl GifDecoder {
    pub fn new(bits: i32, interlace: bool, xsize: usize, ysize: usize, xoff: usize, yoff: usize) -> GifDecoder {
        GifDecoder {
            state: 0,
            bits,
            interlace: i32::from(interlace),
            step: 1,
            repeat: 0,
            xsize,
            ysize,
            xoff,
            yoff,
            x: 0,
            y: 0,
            clear: 0,
            end: 0,
            next: 0,
            codesize: 0,
            codemask: 0,
            bitbuffer: 0,
            bitcount: 0,
            blocksize: 0,
            buffer: vec![0; GIFBUFFER],
            bufferindex: GIFBUFFER,
            lastdata: 0,
            lastcode: 0,
            data: vec![0; GIFTABLE],
            link: vec![0; GIFTABLE],
        }
    }

    /// NEWLINE: false where the C macro returns -1 (the last line of the last pass is done).
    fn newline(&mut self) -> bool {
        self.x = 0;
        self.y += self.step;
        while self.y >= self.ysize {
            match self.interlace {
                1 => {
                    self.repeat = 4;
                    self.y = 4;
                    self.interlace = 2;
                }
                2 => {
                    self.step = 4;
                    self.repeat = 2;
                    self.y = 2;
                    self.interlace = 3;
                }
                3 => {
                    self.step = 2;
                    self.repeat = 1;
                    self.y = 1;
                    self.interlace = 0;
                }
                _ => return false,
            }
        }
        true
    }
}

impl Decoder for GifDecoder {
    fn decode(&mut self, im: &mut Im, buf: &[u8]) -> (i64, i32) {
        let mut ptr = 0usize;
        let mut bytes = buf.len();
        if self.state == 0 {
            if self.bits < 0 || self.bits > 12 {
                return (-1, CODEC_CONFIG);
            }
            self.clear = 1 << self.bits;
            self.end = self.clear + 1;
            if self.interlace != 0 {
                self.interlace = 1;
                self.step = 8;
                self.repeat = 8;
            } else {
                self.step = 1;
            }
            self.state = 1;
        }
        let linesize = im.linesize();
        loop {
            if self.state == 1 {
                self.next = self.clear + 2;
                self.codesize = self.bits as usize + 1;
                self.codemask = (1 << self.codesize) - 1;
                self.bufferindex = GIFBUFFER;
                self.state = 2;
            }
            // (start, length) of the string to copy: in self.buffer, or the one byte lastdata.
            let (from_buffer, start, length);
            if self.bufferindex < GIFBUFFER {
                from_buffer = true;
                start = self.bufferindex;
                length = GIFBUFFER - self.bufferindex;
                self.bufferindex = GIFBUFFER;
            } else {
                while self.bitcount < self.codesize {
                    if self.blocksize > 0 {
                        let c = buf[ptr];
                        ptr += 1;
                        bytes -= 1;
                        self.blocksize -= 1;
                        self.bitbuffer |= u32::from(c) << self.bitcount;
                        self.bitcount += 8;
                    } else {
                        if bytes < 1 {
                            return (ptr as i64, 0);
                        }
                        let c = usize::from(buf[ptr]);
                        if bytes < c + 1 {
                            return (ptr as i64, 0);
                        }
                        self.blocksize = c;
                        ptr += 1;
                        bytes -= 1;
                    }
                }
                let mut c = (self.bitbuffer as usize) & self.codemask;
                self.bitbuffer >>= self.codesize;
                self.bitcount -= self.codesize;
                if c == self.clear {
                    if self.state != 2 {
                        self.state = 1;
                    }
                    continue;
                }
                if c == self.end {
                    break;
                }
                if self.state == 2 {
                    if c > self.clear {
                        return (-1, CODEC_BROKEN);
                    }
                    self.lastdata = c as u8;
                    self.lastcode = c;
                    self.state = 3;
                } else {
                    let thiscode = c;
                    if c > self.next {
                        return (-1, CODEC_BROKEN);
                    }
                    if c == self.next {
                        if self.bufferindex == 0 {
                            return (-1, CODEC_BROKEN);
                        }
                        self.bufferindex -= 1;
                        self.buffer[self.bufferindex] = self.lastdata;
                        c = self.lastcode;
                    }
                    while c >= self.clear {
                        if self.bufferindex == 0 || c >= GIFTABLE {
                            return (-1, CODEC_BROKEN);
                        }
                        self.bufferindex -= 1;
                        self.buffer[self.bufferindex] = self.data[c];
                        c = self.link[c];
                    }
                    self.lastdata = c as u8;
                    if self.next < GIFTABLE {
                        self.data[self.next] = c as u8;
                        self.link[self.next] = self.lastcode;
                        if self.next == self.codemask && self.codesize < GIFBITS {
                            self.codesize += 1;
                            self.codemask = (1 << self.codesize) - 1;
                        }
                        self.next += 1;
                    }
                    self.lastcode = thiscode;
                }
                from_buffer = false;
                start = 0;
                length = 1;
            }
            if self.y >= self.ysize {
                return (-1, CODEC_OVERRUN);
            }
            let bytes_of = |me: &GifDecoder, i: usize| if from_buffer { me.buffer[start + i] } else { me.lastdata };
            // The C decoder's fast paths and its pixel loop write the same pixels when transparency is -1.
            for i in 0..length {
                let value = bytes_of(self, i);
                let at = (self.y + self.yoff) * linesize + self.xoff + self.x;
                im.data[at] = value;
                self.x += 1;
                if self.x >= self.xsize && !self.newline() {
                    return (-1, 0);
                }
            }
        }
        (ptr as i64, 0)
    }
}
