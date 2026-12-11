//! PDF text extraction with panic isolation.
//!
//! `pdf-extract` can panic on malformed input. Extraction is wrapped in
//! `catch_unwind` so encrypted, truncated, or corrupted files become a
//! [`ChunkError`] that the ingestion pipeline records as a skipped file.

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};

use super::text;
use super::{Chunk, ChunkError, ChunkOptions};

/// Extract text and chunk it. Empty extracted text is an error so callers can
/// record a structured skip.
pub(crate) fn chunk(bytes: &[u8], options: &ChunkOptions) -> Result<Vec<Chunk>, ChunkError> {
    let text = extract(bytes)?;
    let chunks = text::chunk(&text, "pdf", options);

    if chunks.is_empty() {
        Err(ChunkError::Empty(
            "pdf contains no extractable text".to_string(),
        ))
    } else {
        Ok(chunks)
    }
}

/// Extract text from PDF bytes, converting errors and panics into
/// [`ChunkError::Pdf`].
pub(crate) fn extract(bytes: &[u8]) -> Result<String, ChunkError> {
    if bytes.is_empty() {
        return Err(ChunkError::Pdf("empty file".to_string()));
    }
    if !bytes.starts_with(b"%PDF-") {
        return Err(ChunkError::Pdf("missing %PDF header".to_string()));
    }

    let extracted = isolate(AssertUnwindSafe(|| {
        pdf_extract::extract_text_from_mem(bytes).map_err(|error| error.to_string())
    }));

    match extracted {
        Ok(text) => {
            if text.trim().is_empty() {
                Err(ChunkError::Empty(
                    "pdf contains no extractable text".to_string(),
                ))
            } else {
                Ok(text)
            }
        }
        Err(error) => Err(ChunkError::Pdf(error)),
    }
}

fn isolate<F>(extract: F) -> Result<String, String>
where
    F: FnOnce() -> Result<String, String> + std::panic::UnwindSafe,
{
    match catch_unwind(extract) {
        Ok(Ok(text)) => Ok(text),
        Ok(Err(error)) => Err(error),
        Err(payload) => Err(format!(
            "panic during extraction: {}",
            panic_message(payload)
        )),
    }
}

fn panic_message(payload: Box<dyn Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_pdf() -> Vec<u8> {
        use lopdf::content::{Content, Operation};
        use lopdf::{Document, Object, Stream, dictionary};

        let mut document = Document::with_version("1.5");
        let pages_id = document.new_object_id();
        let font_id = document.add_object(dictionary! {
            "Type" => "Font",
            "Subtype" => "Type1",
            "BaseFont" => "Helvetica",
        });
        let resources_id = document.add_object(dictionary! {
            "Font" => dictionary! {
                "F1" => font_id,
            },
        });
        let content = Content {
            operations: vec![
                Operation::new("BT", vec![]),
                Operation::new("Tf", vec!["F1".into(), 24.into()]),
                Operation::new("Td", vec![72.into(), 720.into()]),
                Operation::new("Tj", vec![Object::string_literal("Hello PDF")]),
                Operation::new("ET", vec![]),
            ],
        };
        let content_id =
            document.add_object(Stream::new(dictionary! {}, content.encode().unwrap()));
        let page_id = document.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "Contents" => content_id,
            "Resources" => resources_id,
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        });
        let pages = dictionary! {
            "Type" => "Pages",
            "Kids" => vec![page_id.into()],
            "Count" => 1,
        };
        document.objects.insert(pages_id, Object::Dictionary(pages));
        let catalog_id = document.add_object(dictionary! {
            "Type" => "Catalog",
            "Pages" => pages_id,
        });
        document.trailer.set("Root", catalog_id);
        document.compress();

        let mut bytes = Vec::new();
        document.save_to(&mut bytes).unwrap();
        bytes
    }

    #[test]
    fn extracts_text_from_a_valid_pdf() {
        let bytes = sample_pdf();

        let text = extract(&bytes).unwrap();
        assert!(text.contains("Hello"), "unexpected text: {text:?}");
        assert!(text.contains("PDF"), "unexpected text: {text:?}");

        let chunks = chunk(&bytes, &ChunkOptions::default()).unwrap();
        assert!(!chunks.is_empty());
        assert!(chunks.iter().all(|chunk| chunk.language == "pdf"));
    }

    #[test]
    fn empty_and_truncated_pdfs_are_errors() {
        assert!(matches!(extract(b""), Err(ChunkError::Pdf(_))));
        assert!(matches!(extract(b"not a pdf"), Err(ChunkError::Pdf(_))));
        assert!(matches!(
            extract(b"%PDF-1.4\ntruncated"),
            Err(ChunkError::Pdf(_))
        ));
    }

    #[test]
    fn corrupted_pdf_is_an_error_not_a_panic() {
        let bytes = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF";
        let result = extract(bytes);

        assert!(result.is_err());
    }

    #[test]
    fn panics_are_converted_to_errors() {
        let result = isolate(|| panic!("synthetic extraction panic"));

        let error = result.unwrap_err();
        assert!(error.contains("synthetic extraction panic"));
    }
}
