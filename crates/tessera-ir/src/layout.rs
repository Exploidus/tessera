#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwizzleConfig {
    pub rows: usize,
    pub cols: usize,
    pub elem_bytes: usize,
    pub shift: usize,
    pub mask: usize,
}

impl SwizzleConfig {
    pub fn compute(rows: usize, cols: usize, elem_bytes: usize) -> Self {
        let elements_per_line = 128 / elem_bytes.max(1);
        let shift = if elements_per_line >= 16 { 3 } else { 2 };
        // The XOR term must never push a column outside [0, cols): otherwise the
        // swizzled offset spills into the next row and the mapping stops being a
        // permutation. Only power-of-two widths can be XOR-swizzled safely.
        let col_mask = if cols.is_power_of_two() { cols - 1 } else { 0 };
        let mask = col_mask.min(0x1F);

        Self {
            rows,
            cols,
            elem_bytes,
            shift,
            mask,
        }
    }

    pub fn swizzled_offset(&self, row: usize, col: usize) -> usize {
        let swizzled_col = col ^ ((row >> self.shift) & self.mask);
        row * self.cols + swizzled_col
    }

    pub fn emit_ptx_swizzle(
        &self,
        row_reg: &str,
        col_reg: &str,
        stride_bytes: usize,
    ) -> (String, String) {
        let mut asm = String::new();
        let swizzled_col = "%swiz_col";
        let row_offset = "%swiz_row_off";
        let final_byte_off = "%swiz_byte_off";
        let temp_shift = "%swiz_shift";

        asm.push_str(&format!(
            "    shr.u32 {}, {}, {};\n",
            temp_shift, row_reg, self.shift
        ));
        asm.push_str(&format!(
            "    and.b32 {}, {}, {};\n",
            temp_shift, temp_shift, self.mask
        ));
        asm.push_str(&format!(
            "    xor.b32 {}, {}, {};\n",
            swizzled_col, col_reg, temp_shift
        ));
        asm.push_str(&format!(
            "    mul.lo.u32 {}, {}, {};\n",
            row_offset, row_reg, stride_bytes
        ));
        asm.push_str(&format!(
            "    mad.lo.u32 {}, {}, {}, {};\n",
            final_byte_off, swizzled_col, self.elem_bytes, row_offset
        ));

        (asm, final_byte_off.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero_bank_conflicts_for_contiguous_loads() {
        let swizzle = SwizzleConfig::compute(64, 64, 4);
        let mut banks = std::collections::HashSet::new();
        for tid in 0..32 {
            let row = tid;
            let col = tid;
            let offset = swizzle.swizzled_offset(row, col);
            let bank = (offset * 4 / 4) % 32;
            banks.insert(bank);
        }
        assert_eq!(banks.len(), 32);
    }

    #[test]
    fn test_swizzle_stays_inside_row_and_is_a_permutation() {
        for &cols in &[8usize, 16, 32, 64, 128] {
            let swizzle = SwizzleConfig::compute(256, cols, 2);
            for row in 0..256 {
                let mut seen = std::collections::HashSet::new();
                for col in 0..cols {
                    let off = swizzle.swizzled_offset(row, col);
                    assert!(off >= row * cols && off < (row + 1) * cols);
                    seen.insert(off);
                }
                assert_eq!(seen.len(), cols);
            }
        }
    }

    #[test]
    fn test_swizzle_disabled_for_non_power_of_two_width() {
        let swizzle = SwizzleConfig::compute(32, 24, 4);
        assert_eq!(swizzle.mask, 0);
        assert_eq!(swizzle.swizzled_offset(5, 7), 5 * 24 + 7);
    }
}
