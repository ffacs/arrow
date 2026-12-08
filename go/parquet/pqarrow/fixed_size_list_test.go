// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package pqarrow

import (
	"bytes"
	"context"
	"encoding/base64"
	"testing"

	"github.com/apache/arrow/go/v17/arrow"
	"github.com/apache/arrow/go/v17/arrow/array"
	"github.com/apache/arrow/go/v17/arrow/bitutil"
	"github.com/apache/arrow/go/v17/arrow/flight"
	"github.com/apache/arrow/go/v17/arrow/memory"
	"github.com/apache/arrow/go/v17/parquet"
	"github.com/apache/arrow/go/v17/parquet/file"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func convertTypeToVarList(dt arrow.DataType) arrow.DataType {
	switch t := dt.(type) {
	case *arrow.FixedSizeListType:
		elem := t.ElemField()
		elem.Type = convertTypeToVarList(elem.Type)
		return arrow.ListOfField(elem)
	case *arrow.ListType:
		elem := t.ElemField()
		elem.Type = convertTypeToVarList(elem.Type)
		return arrow.ListOfField(elem)
	default:
		return dt
	}
}

// convertArrayToVarList converts FixedSizeList arrays into canonical 3-level
// variable-length List arrays where null FixedSizeList entries occupy 0 child
// slots (matching the Parquet encoding produced by Arrow >=18 / parquet-rs).
func convertArrayToVarList(t *testing.T, mem memory.Allocator, arr arrow.Array) arrow.Array {
	t.Helper()
	switch a := arr.(type) {
	case *array.FixedSizeList:
		listSize := int(a.DataType().(*arrow.FixedSizeListType).Len())
		values := a.ListValues()
		n := a.Len()

		offsetsBuf := memory.NewResizableBuffer(mem)
		defer offsetsBuf.Release()
		offsetsBuf.Resize(arrow.Int32Traits.BytesRequired(n + 1))
		offsets := arrow.Int32Traits.CastFromBytes(offsetsBuf.Bytes())

		var validityBuf *memory.Buffer
		if a.NullN() > 0 {
			validityBuf = memory.NewResizableBuffer(mem)
			defer validityBuf.Release()
			validityBuf.Resize(int(bitutil.BytesForBits(int64(n))))
			clear(validityBuf.Bytes())
		}

		pieces := make([]arrow.Array, 0)
		defer func() { releaseArrays(pieces) }()

		var cur int32
		offsets[0] = 0
		for i := 0; i < n; i++ {
			if a.IsValid(i) {
				if validityBuf != nil {
					bitutil.SetBit(validityBuf.Bytes(), i)
				}
				start := int64((a.Data().Offset() + i) * listSize)
				pieces = append(pieces, array.NewSlice(values, start, start+int64(listSize)))
				cur += int32(listSize)
			}
			offsets[i+1] = cur
		}

		var rawChild arrow.Array
		if len(pieces) == 0 {
			rawChild = array.MakeArrayOfNull(mem, values.DataType(), 0)
		} else {
			var err error
			rawChild, err = array.Concatenate(pieces, mem)
			require.NoError(t, err)
		}
		defer rawChild.Release()

		child := convertArrayToVarList(t, mem, rawChild)
		defer child.Release()

		listType := convertTypeToVarList(a.DataType())
		data := array.NewData(listType, n, []*memory.Buffer{validityBuf, offsetsBuf}, []arrow.ArrayData{child.Data()}, a.NullN(), 0)
		defer data.Release()
		return array.MakeFromData(data)

	case *array.List:
		child := convertArrayToVarList(t, mem, a.ListValues())
		defer child.Release()
		listType := convertTypeToVarList(a.DataType())
		data := array.NewData(listType, a.Len(), a.Data().Buffers(), []arrow.ArrayData{child.Data()}, a.NullN(), a.Data().Offset())
		defer data.Release()
		return array.MakeFromData(data)

	default:
		arr.Retain()
		return arr
	}
}

func makeSingleColTable(field arrow.Field, arr arrow.Array) arrow.Table {
	cnk := arrow.NewChunked(field.Type, []arrow.Array{arr})
	defer cnk.Release()
	col := arrow.NewColumn(field, cnk)
	defer col.Release()
	return array.NewTable(arrow.NewSchema([]arrow.Field{field}, nil), []arrow.Column{*col}, int64(arr.Len()))
}

func writeParquetBytes(t *testing.T, mem memory.Allocator, tbl arrow.Table, canonicalVarList bool) []byte {
	t.Helper()
	var buf bytes.Buffer
	writeProps := parquet.NewWriterProperties(parquet.WithAllocator(mem))
	chunkSize := tbl.NumRows()
	if chunkSize == 0 {
		chunkSize = 1
	}

	if !canonicalVarList {
		arrowProps := NewArrowWriterProperties(WithStoreSchema(), WithAllocator(mem))
		require.NoError(t, WriteTable(tbl, &buf, chunkSize, writeProps, arrowProps))
		return buf.Bytes()
	}

	serialized := flight.SerializeSchema(tbl.Schema(), mem)
	md := arrow.NewMetadata([]string{"ARROW:schema"}, []string{base64.StdEncoding.EncodeToString(serialized)})

	fields := make([]arrow.Field, tbl.NumCols())
	cols := make([]arrow.Column, tbl.NumCols())
	for i := 0; i < int(tbl.NumCols()); i++ {
		f := tbl.Schema().Field(i)
		f.Type = convertTypeToVarList(f.Type)
		fields[i] = f

		inChunks := tbl.Column(i).Data().Chunks()
		outChunks := make([]arrow.Array, len(inChunks))
		for c, ch := range inChunks {
			outChunks[c] = convertArrayToVarList(t, mem, ch)
		}
		cnk := arrow.NewChunked(f.Type, outChunks)
		releaseArrays(outChunks)
		col := arrow.NewColumn(f, cnk)
		cnk.Release()
		cols[i] = *col
	}
	defer func() {
		for i := range cols {
			cols[i].Release()
		}
	}()

	varListTbl := array.NewTable(arrow.NewSchema(fields, &md), cols, tbl.NumRows())
	defer varListTbl.Release()

	// Do not pass WithStoreSchema() so FileWriter preserves the ARROW:schema
	// metadata carrying the original FixedSizeList schema.
	arrowProps := NewArrowWriterProperties(WithAllocator(mem))
	require.NoError(t, WriteTable(varListTbl, &buf, chunkSize, writeProps, arrowProps))
	return buf.Bytes()
}

func readAndVerifyFixedSizeList(t *testing.T, mem memory.Allocator, parquetBytes []byte, expected arrow.Table) {
	t.Helper()

	pf, err := file.NewParquetReader(bytes.NewReader(parquetBytes))
	require.NoError(t, err)
	defer pf.Close()

	rdr, err := NewFileReader(pf, ArrowReadProperties{}, mem)
	require.NoError(t, err)

	got, err := rdr.ReadTable(context.Background())
	require.NoError(t, err)
	defer got.Release()

	require.Equal(t, expected.NumCols(), got.NumCols())
	require.Equal(t, expected.NumRows(), got.NumRows())
	for i := 0; i < int(expected.NumCols()); i++ {
		expCol := expected.Column(i).Data()
		gotCol := got.Column(i).Data()
		require.Equal(t, len(expCol.Chunks()), len(gotCol.Chunks()))
		for c := 0; c < len(expCol.Chunks()); c++ {
			expChunk := expCol.Chunk(c)
			gotChunk := gotCol.Chunk(c)
			assert.Truef(t, arrow.TypeEqual(expChunk.DataType(), gotChunk.DataType()),
				"col %d type mismatch: expected %s, got %s", i, expChunk.DataType(), gotChunk.DataType())
			assert.Equal(t, expChunk.NullN(), gotChunk.NullN())
			assert.Truef(t, array.Equal(expChunk, gotChunk),
				"col %d chunk %d mismatch:\nexpected: %s\ngot:      %s",
				i, c, expChunk, gotChunk)
			if fsl, ok := gotChunk.(*array.FixedSizeList); ok {
				listSize := int(fsl.DataType().(*arrow.FixedSizeListType).Len())
				require.Equal(t, fsl.Len()*listSize, fsl.ListValues().Len(),
					"FixedSizeList child length must equal length * listSize")
			}
		}
	}
}

func TestFixedSizeListNullableRoundTrip(t *testing.T) {
	cases := []struct {
		name             string
		dt               arrow.DataType
		json             string
		canonicalVarList bool
		build            func(mem memory.Allocator) arrow.Array
	}{
		{
			name: "non-null baseline (direct write)",
			dt:   arrow.FixedSizeListOf(3, arrow.PrimitiveTypes.Int16),
			json: `[[1, 2, 3], [4, 5, 6], [7, 8, 9]]`,
		},
		{
			name: "single valid run with surrounding nulls (direct write)",
			dt:   arrow.FixedSizeListOf(3, arrow.PrimitiveTypes.Int16),
			json: `[null, [1, 2, 3], null]`,
		},
		{
			// Exercises the final index: old `for x := 1; x < data.Len(); x++` skipped it and
			// returned a corrupted FixedSizeList whose child length was 3 instead of 6.
			name: "trailing null at last index (direct write)",
			dt:   arrow.FixedSizeListOf(3, arrow.PrimitiveTypes.Int16),
			json: `[[1, 2, 3], null]`,
		},
		{
			name: "all null (direct write)",
			dt:   arrow.FixedSizeListOf(3, arrow.PrimitiveTypes.Int16),
			json: `[null, null, null]`,
		},
		{
			name: "empty array (direct write)",
			dt:   arrow.FixedSizeListOf(3, arrow.PrimitiveTypes.Int16),
			json: `[]`,
		},
		{
			name:             "mixed alternating and contiguous null runs",
			dt:               arrow.FixedSizeListOf(3, arrow.PrimitiveTypes.Int16),
			json:             `[null, [1, 2, 3], null, null, [4, 5, 6], [7, 8, 9], null]`,
			canonicalVarList: true,
		},
		{
			name:             "list size 1 with mixed nulls",
			dt:               arrow.FixedSizeListOf(1, arrow.PrimitiveTypes.Int16),
			json:             `[null, [1], null, [2], [3], null]`,
			canonicalVarList: true,
		},
		{
			name:             "nested FixedSizeList with nulls at outer inner and leaf levels",
			dt:               arrow.FixedSizeListOf(2, arrow.FixedSizeListOf(2, arrow.PrimitiveTypes.Int16)),
			json:             `[[[1, 2], [3, null]], null, [[5, 6], null], [null, [7, 8]]]`,
			canonicalVarList: true,
		},
		{
			name:             "List of nullable FixedSizeList",
			dt:               arrow.ListOf(arrow.FixedSizeListOf(2, arrow.PrimitiveTypes.Int16)),
			json:             `[[[1, 2], null, [3, 4]], null, [null, [5, null]], []]`,
			canonicalVarList: true,
		},
		{
			// >1024 alternating runs exercises the high-run-count compute.Take path.
			name:             "high run count alternating float32 vectors",
			dt:               arrow.FixedSizeListOf(4, arrow.PrimitiveTypes.Float32),
			canonicalVarList: true,
			build: func(mem memory.Allocator) arrow.Array {
				const n = 2200
				bldr := array.NewFixedSizeListBuilder(mem, 4, arrow.PrimitiveTypes.Float32)
				defer bldr.Release()
				vb := bldr.ValueBuilder().(*array.Float32Builder)
				for i := 0; i < n; i++ {
					if i%2 == 0 {
						bldr.Append(true)
						base := float32(i * 4)
						vb.AppendValues([]float32{base, base + 1, base + 2, base + 3}, nil)
					} else {
						bldr.AppendNull()
					}
				}
				return bldr.NewArray()
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			mem := memory.NewCheckedAllocator(memory.DefaultAllocator)
			defer mem.AssertSize(t, 0)

			var arr arrow.Array
			if tc.build != nil {
				arr = tc.build(mem)
			} else {
				var err error
				arr, _, err = array.FromJSON(mem, tc.dt, bytes.NewReader([]byte(tc.json)))
				require.NoError(t, err)
			}
			defer arr.Release()

			field := arrow.Field{Name: "root", Type: tc.dt, Nullable: true}
			tbl := makeSingleColTable(field, arr)
			defer tbl.Release()

			data := writeParquetBytes(t, mem, tbl, tc.canonicalVarList)
			readAndVerifyFixedSizeList(t, mem, data, tbl)
		})
	}
}

func TestBuildFixedSizeListArrayValidation(t *testing.T) {
	mem := memory.NewCheckedAllocator(memory.DefaultAllocator)
	defer mem.AssertSize(t, 0)

	tests := []struct {
		name        string
		length      int
		offsets     []int32
		nullCount   int64
		validity    []byte
		itemLen     int
		errContains string
	}{
		{
			name:        "nonzero first offset",
			length:      1,
			offsets:     []int32{1, 3},
			itemLen:     3,
			errContains: "first offset must be zero",
		},
		{
			name:        "trailing child values",
			length:      1,
			offsets:     []int32{0, 2},
			itemLen:     3,
			errContains: "final offset 2 does not match decoded child length 3",
		},
		{
			name:        "final offset beyond child values",
			length:      1,
			offsets:     []int32{0, 3},
			itemLen:     2,
			errContains: "final offset 3 does not match decoded child length 2",
		},
		{
			name:        "nullable trailing child values",
			length:      2,
			offsets:     []int32{0, 2, 2},
			nullCount:   1,
			validity:    []byte{0x01},
			itemLen:     3,
			errContains: "final offset 2 does not match decoded child length 3",
		},
		{
			name:        "valid parent with wrong child span",
			length:      2,
			offsets:     []int32{0, 1, 2},
			itemLen:     2,
			errContains: "expected all lists to be of size=2, but index 0 had size=1",
		},
		{
			name:        "valid parent at last index with wrong child span",
			length:      2,
			offsets:     []int32{0, 2, 3},
			itemLen:     3,
			errContains: "expected all lists to be of size=2, but index 1 had size=1",
		},
		{
			name:        "null parent consumes child values",
			length:      2,
			offsets:     []int32{0, 1, 1},
			nullCount:   2,
			validity:    []byte{0x00},
			itemLen:     1,
			errContains: "null fixed-size list at index 0 consumed 1 child values",
		},
		{
			name:        "missing validity bitmap with nonzero nullCount",
			length:      1,
			offsets:     []int32{0, 0},
			nullCount:   1,
			itemLen:     0,
			errContains: "expected non-null validity bitmap when null_count=1",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			listType := arrow.FixedSizeListOf(2, arrow.PrimitiveTypes.Int32)
			field := arrow.Field{Type: listType, Nullable: true}
			lr := &listReader{rctx: &readerCtx{mem: mem}, field: &field}

			bldr := array.NewInt32Builder(mem)
			bldr.AppendValues(make([]int32, tc.itemLen), nil)
			item := bldr.NewArray()
			bldr.Release()
			defer item.Release()

			var validity *memory.Buffer
			if tc.validity != nil {
				validity = memory.NewBufferBytes(tc.validity)
				defer validity.Release()
			}

			out, err := lr.buildFixedSizeListArray(tc.length, tc.offsets, validity, tc.nullCount, item)
			if out != nil {
				out.Release()
			}
			require.ErrorContains(t, err, tc.errContains)
		})
	}
}

func TestBuildFixedSizeListArrayDirectTakeAndCorruptParquet(t *testing.T) {
	t.Run("high run count Take path", func(t *testing.T) {
		mem := memory.NewCheckedAllocator(memory.DefaultAllocator)
		defer mem.AssertSize(t, 0)

		const (
			length   = 2048
			listSize = 2
		)
		validityBytes := make([]byte, bitutil.BytesForBits(length))
		offsets := make([]int32, length+1)
		validCount := 0
		for i := 0; i < length; i++ {
			offsets[i] = int32(validCount * listSize)
			if i%2 == 0 {
				bitutil.SetBit(validityBytes, i)
				validCount++
			}
		}
		offsets[length] = int32(validCount * listSize)

		bldr := array.NewInt32Builder(mem)
		vals := make([]int32, validCount*listSize)
		for i := range vals {
			vals[i] = int32(i)
		}
		bldr.AppendValues(vals, nil)
		item := bldr.NewArray()
		bldr.Release()
		defer item.Release()

		validity := memory.NewBufferBytes(validityBytes)
		defer validity.Release()

		listType := arrow.FixedSizeListOf(listSize, arrow.PrimitiveTypes.Int32)
		field := arrow.Field{Type: listType, Nullable: true}
		lr := &listReader{rctx: &readerCtx{mem: mem}, field: &field}

		out, err := lr.buildFixedSizeListArray(length, offsets, validity, length/2, item)
		require.NoError(t, err)
		defer out.Release()

		fsl := out.Chunk(0).(*array.FixedSizeList)
		child := fsl.ListValues().(*array.Int32)
		require.Equal(t, length, fsl.Len())
		require.Equal(t, length/2, fsl.NullN())
		require.Equal(t, length*listSize, child.Len())
		for i := 0; i < length; i++ {
			if i%2 == 0 {
				assert.True(t, fsl.IsValid(i))
				assert.Equal(t, int32((i/2)*listSize), child.Value(i*listSize))
				assert.Equal(t, int32((i/2)*listSize+1), child.Value(i*listSize+1))
			} else {
				assert.True(t, fsl.IsNull(i))
				assert.True(t, child.IsNull(i*listSize))
				assert.True(t, child.IsNull(i*listSize+1))
			}
		}
	})

	t.Run("invalid Parquet valid list length rejected on ReadColumn", func(t *testing.T) {
		mem := memory.NewCheckedAllocator(memory.DefaultAllocator)
		defer mem.AssertSize(t, 0)

		// Write a variable-length List<Int16> with a 2-element list, but store ARROW:schema
		// claiming FixedSizeList<Int16>[3].
		fslSchema := arrow.NewSchema([]arrow.Field{
			{Name: "root", Type: arrow.FixedSizeListOf(3, arrow.PrimitiveTypes.Int16), Nullable: true},
		}, nil)
		serialized := flight.SerializeSchema(fslSchema, mem)
		md := arrow.NewMetadata([]string{"ARROW:schema"}, []string{base64.StdEncoding.EncodeToString(serialized)})

		listType := arrow.ListOf(arrow.PrimitiveTypes.Int16)
		badArr, _, err := array.FromJSON(mem, listType, bytes.NewReader([]byte(`[[1, 2, 3], [4, 5]]`)))
		require.NoError(t, err)
		defer badArr.Release()

		field := arrow.Field{Name: "root", Type: listType, Nullable: true}
		cnk := arrow.NewChunked(listType, []arrow.Array{badArr})
		col := arrow.NewColumn(field, cnk)
		cnk.Release()
		defer col.Release()
		tbl := array.NewTable(arrow.NewSchema([]arrow.Field{field}, &md), []arrow.Column{*col}, 2)
		defer tbl.Release()

		var buf bytes.Buffer
		require.NoError(t, WriteTable(tbl, &buf, 2,
			parquet.NewWriterProperties(parquet.WithAllocator(mem)),
			NewArrowWriterProperties(WithAllocator(mem))))

		pf, err := file.NewParquetReader(bytes.NewReader(buf.Bytes()))
		require.NoError(t, err)
		defer pf.Close()

		rdr, err := NewFileReader(pf, ArrowReadProperties{}, mem)
		require.NoError(t, err)
		colRdr, err := rdr.GetColumn(context.Background(), 0)
		require.NoError(t, err)
		defer colRdr.Release()
		chunked, err := rdr.ReadColumn([]int{0}, colRdr)
		if chunked != nil {
			chunked.Release()
		}
		require.ErrorContains(t, err, "expected all lists to be of size=3, but index 1 had size=2")
	})
}
