import googleAI from '@genkit-ai/googleai';
import { gemini25FlashLite } from '@genkit-ai/googleai';
import {  genkit,z } from 'genkit';
import {Document} from '@genkit-ai/ai'
import { readFile } from 'fs/promises';
import path from 'path';
//import { devLocalIndexerRef,devLocalRetrieverRef,devLocalVectorstore } from '@genkit-ai/dev-local-vectorstore';
import {
  pinecone,
  pineconeRetrieverRef,
  pineconeIndexerRef,
} from 'genkitx-pinecone';

import pdf from 'pdf-parse-new'

import * as dotenv from "dotenv"
import { chunk } from 'llm-chunk';

dotenv.config()

export const ai= genkit({
    plugins:[
      googleAI({apiKey:process.env.GEMINI_API_KEY as string}),
      // devLocalVectorstore([{
      //   indexName:"menuQA",
      //   embedder:googleAI.embedder("gemini-embedding-001")
      // }])
       pinecone([
      {
        indexId: 'test2',
        embedder: googleAI.embedder('gemini-embedding-001'),
        clientParams:{
          apiKey:process.env.PINECONE_API as string,
        },        
      },
    ]),
    ],
    
})

// export const demoRtr=devLocalRetrieverRef('menuQA')
// export const demoIdx=devLocalIndexerRef('menuQA')

// To specify an index:
export const bobFactsRetriever = pineconeRetrieverRef({
  indexId:'test2',
});

export const bobFactsIndexer = pineconeIndexerRef({
  indexId:'test2',
});

const chunkingConfig = {
  minLength: 1000,
  maxLength: 2000,
  splitter: 'sentence',
  overlap: 100,
  delimiters: '',
} as any;

async function extractTextFromPdf(filePath: string) {
  const pdfFile = path.resolve(filePath);
  const dataBuffer = await readFile(pdfFile);
  const data = await pdf(dataBuffer);
  return data.text;
}

export const indexMenu = ai.defineFlow(
  {
    name: 'indexMenu',
    outputSchema: z.object({
      success: z.boolean(),
      documentsIndexed: z.number(),
      error: z.string().optional(),
    }),
  },
  async () => {
    try {
      const filePath = "./src/BSEHons New curriculum.pdf"

      // Read the pdf
      const pdfTxt = await ai.run('extract-text', () => extractTextFromPdf(filePath));

      // Divide the pdf text into segments
      const chunks = await ai.run('chunk-it', async () => chunk(pdfTxt, chunkingConfig));

      // Convert chunks of text into documents to store in the index.
      const documents = chunks.map((text) => {
        return Document.fromText(text, { filePath });
      });

      // Add documents to the index
      // await ai.index({
      //   indexer: demoIdx,
      //   documents,
      // });

      await ai.index({ indexer: bobFactsIndexer, documents,options:{
        namespace:"test2"
      } });

      return {
        success: true,
        documentsIndexed: documents.length,
      };
    } catch (err) {
      // For unexpected errors that throw exceptions
      return {
        success: false,
        documentsIndexed: 0,
        error: err instanceof Error ? err.message : String(err),
      };
    }
  },
);
export const testFlow = ai.defineFlow(
  {
    name: 'testFlow',
    inputSchema: z.string(),
    outputSchema: z.string()
  },
  async (query:string) => {
    
      
    let docs = await ai.retrieve({ retriever: bobFactsRetriever, query,options:{
      namespace:"test2",k:10
    },
   });

    const response = await ai.generate({
      model: gemini25FlashLite,
      prompt: query,
      docs
    });
    return response.text
  }
);